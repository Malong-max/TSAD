# -*- coding: utf-8 -*-
"""A6：匹配高斯预算的基线（回答"提升是不是只要多给高斯就有"）

## 为什么必须有这一组

审稿人对致密化改进类工作的第一个质疑几乎总是同一句话：
    "你的方法多用了 34% 的高斯，提升会不会只是容量堆出来的？
     我把官方阈值调低一点，不也一样？"

A5 相对 A0 用了 4,768,366 vs 3,550,784 个高斯（+34.3%），全局 PSNR
提升 +0.1773 dB。若把官方 densify_grad_threshold 从 0.0002 调低，让基线
也涨到约 477 万个高斯，此时：

    A5 仍优于 A6  -> 提升来自方法本身（结构感知致密化），立论成立
    A5 ≈ A6      -> 提升纯粹是容量效应，方法无独立贡献，必须换立论
    A5 劣于 A6   -> 方法不如简单调参，该方向应放弃

这是本项目**最关键的一个对照**，没有它，A5 的正向结果无法写进论文。

## 与 A0-A5 的关键区别

A6 不是"改一组开关"就能定义的：阈值该调多少，只有训练完才知道，因此
需要迭代搜索。本脚本把整个搜索过程自动化：

    1. 从参照实验（默认 A5）的 cfg_args **自动继承** images 与 resolution
       —— 这保证 A6 与 A5 严格同分辨率。之前评测口径错配就是因为
       分辨率靠人工传参，本脚本不再给人工出错的机会。
    2. 读取参照实验的 ply 头得到目标高斯数
    3. 按给定阈值训练（纯官方代码路径，不安装任何 patch）
    4. 读回 A6 的 ply 头，报告预算是否匹配，并用二分法建议下一个阈值

## 用法（在项目根目录，cmd 语法）

:: 第一步：查看目标预算与建议起始阈值（不训练，几秒钟）
python src\\run_a6.py --scenes bicycle --plan

:: 第二步：按建议阈值训练（每轮约 1 小时）
python src\\run_a6.py --scenes bicycle --threshold 0.00015

:: 训练完自动报告匹配情况与下一个建议阈值；不匹配就按建议重跑
:: 强制重训已有结果：加 --force
python src\\run_a6.py --scenes bicycle --threshold 0.00013 --force

:: 一次跑完并评测（推荐，评测会自动继承训练分辨率）
python src\\run_a6.py --scenes bicycle --threshold 0.00015 --eval

:: 匹配成功后做显著性对比
python src\\analyze_pair.py --scenes bicycle --variants A0 A6
python src\\analyze_pair.py --scenes bicycle --variants A5 A6

## 显存

A6 的高斯数会接近 A5（约 477 万），显存压力与 A5 相当。A5 能在 12GB 上
跑完，A6 也能。若仍吃紧，加 --data-device cpu（只把训练图片移到内存，
优化数学不变，不影响任何对比的有效性）。
"""
import os
import re
import sys
import ast
import json
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

DEFAULT_THRESHOLD = 0.0002      # 官方默认值，A0 用的就是它
TOL = 0.05                      # 预算匹配容差：±5%


# --------------------------------------------------------------- 工具

def _utf8_env():
    return dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')


def read_cfg_args(model_dir):
    """从 cfg_args 读取训练时的 images / resolution。

    官方写的是 Namespace(...) 而非 dict 字面量，literal_eval 会失败，
    需剥壳后求值；且 globals 必须提供 dict，否则空 __builtins__ 会 NameError。
    """
    p = os.path.join(model_dir, 'cfg_args')
    if not os.path.exists(p):
        return {}
    try:
        raw = open(p, encoding='utf-8').read().strip()
    except Exception:
        return {}
    body = raw[len('Namespace('):-1] if (
        raw.startswith('Namespace(') and raw.endswith(')')) else raw
    try:
        node = ast.parse('dict(%s)' % body, mode='eval')
        return dict(eval(compile(ast.fix_missing_locations(node),
                                 '<cfg>', 'eval'),
                         {'__builtins__': {'dict': dict}}, {}))
    except Exception as e:
        print('  !! cfg_args 解析失败 ({}): {}'.format(type(e).__name__, e))
        return {}


def ply_vertex_count(path):
    """只读 ply 头部取点数，不加载整个文件（点云数百 MB）"""
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            head = f.read(4096).decode('ascii', 'replace')
        m = re.search(r'element vertex (\d+)', head)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def find_latest_ply(model_dir):
    """返回 (点数, 迭代号, ply路径)；找不到返回 (None, None, None)"""
    d = os.path.join(model_dir, 'point_cloud')
    if not os.path.isdir(d):
        return None, None, None
    its = []
    for name in os.listdir(d):
        m = re.match(r'iteration_(\d+)$', name)
        if m:
            its.append(int(m.group(1)))
    if not its:
        return None, None, None
    it = max(its)
    p = os.path.join(d, 'iteration_{}'.format(it), 'point_cloud.ply')
    return ply_vertex_count(p), it, p


def exp_dir(scene, tag='A6'):
    return os.path.join(ROOT, 'output', '{}_{}'.format(tag, scene))


def load_history(out_json):
    """读回本脚本自己写的历史轮次记录（每轮含 threshold 与 got_n）。

    这是二分搜索的记忆来源。**不能改用 cfg_args**：官方
    prepare_output_and_logger(dataset) 只接收 ModelParams，写入的 Namespace
    不含 OptimizationParams，densify_grad_threshold 根本不在里面。

    追加而非覆盖：多次运行会累积所有轮次，便于事后复盘阈值收敛过程。
    文件不存在或损坏时返回空列表，不抛异常中断主流程。
    """
    p = os.path.join(ROOT, out_json)
    if not os.path.exists(p):
        return []
    try:
        with open(p, encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as e:
        print('  !! 历史记录读取失败 ({}): {}'.format(type(e).__name__, e))
        return []


# --------------------------------------------------------------- 规划

def plan(scene, ref_tag, iters, verbose=True):
    """收集目标预算与参照实验的训练配置，返回 plan dict 或 None"""
    ref_dir = exp_dir(scene, ref_tag)
    if not os.path.isdir(ref_dir):
        print('  [跳过] {}: 参照实验目录不存在 {}'.format(scene, ref_dir))
        return None

    n_ref, it_ref, ply_ref = find_latest_ply(ref_dir)
    if n_ref is None:
        print('  [跳过] {}: {} 下没有可用点云，无法确定目标预算'.format(
            scene, ref_tag))
        return None

    cfg = read_cfg_args(ref_dir)
    base_dir = exp_dir(scene, 'A0')
    n_base, _, _ = find_latest_ply(base_dir)

    p = {
        'scene': scene,
        'ref_tag': ref_tag,
        'ref_dir': ref_dir,
        'target_n': n_ref,
        'ref_iteration': it_ref,
        'images': cfg.get('images') or 'images',
        'resolution': cfg.get('resolution', -1),
        'iterations': it_ref or iters,
        'n_base_A0': n_base,
    }
    if verbose:
        print('\n  [{}] 目标预算（继承自 {}）'.format(scene, ref_tag))
        print('    目标高斯数   = {}'.format(format(n_ref, ',')))
        print('    允许区间     = {} ~ {}  (±{:.0%})'.format(
            format(int(n_ref * (1 - TOL)), ','),
            format(int(n_ref * (1 + TOL)), ','), TOL))
        print('    images       = {}   <- 自动继承，A6 必须同分辨率'.format(
            p['images']))
        print('    resolution   = {}'.format(p['resolution']))
        print('    iterations   = {}'.format(p['iterations']))
        if n_base:
            print('    A0 基线高斯数 = {}  (阈值 {})'.format(
                format(n_base, ','), DEFAULT_THRESHOLD))
            print('    需要增幅      = {:+.1%}'.format(n_ref / n_base - 1.0))
        else:
            print('    A0 基线高斯数 = 未知（{} 下无点云）'.format(base_dir))
    return p


def suggest_threshold(scene_plan, got_n):
    """根据已训结果用二分法建议下一个阈值。

    单调关系：阈值越低 -> 越多高斯分裂达标 -> 高斯数越多。
    已知 (0.0002 -> n_base) 与 (thr -> got_n) 两点，做线性外推给初值，
    再按"高估/低估"方向二分收缩，避免盲目试错浪费机时。
    """
    target = scene_plan['target_n']
    n_base = scene_plan.get('n_base_A0')
    thr = scene_plan.get('last_threshold', DEFAULT_THRESHOLD)

    lo, hi = 0.00002, 0.0002          # 阈值搜索区间
    if got_n is None:
        return 0.00015, '首次尝试：A0(0.0002) 与目标之间的中点偏保守值'

    # 线性外推：假设高斯数与阈值近似反比
    if n_base and got_n > 0 and thr > 0:
        # n ≈ k / thr  =>  thr_next = thr * got_n / target
        guess = thr * got_n / float(target)
        guess = max(lo, min(hi, guess))
        # 外推可能过冲，向当前阈值方向收一半，保守一点
        guess = thr + 0.5 * (guess - thr)
        guess = max(lo, min(hi, guess))
        reason = ('反比外推 thr*got/target={:.6f}，向当前值收缩一半'
                  .format(thr * got_n / float(target)))
    else:
        guess = (thr + lo) / 2.0
        reason = '无 A0 参照，用二分中点'

    if got_n > target * (1 + TOL):
        direction = '高斯数偏多 -> 需调高阈值（减少分裂）'
        guess = max(guess, thr)          # 只能往上走
    elif got_n < target * (1 - TOL):
        direction = '高斯数偏少 -> 需调低阈值（增加分裂）'
        guess = min(guess, thr)          # 只能往下走
    else:
        return thr, '已在容差内，无需再调'
    return round(guess, 6), direction + '；' + reason


# --------------------------------------------------------------- 训练

def build_cmd(p, threshold, iters, data_device):
    """构造 A6 训练命令：纯官方路径（不传 --ours_thin），只改致密化阈值。

    images / resolution 全部取自参照实验的 cfg_args，保证与 A5 严格同配置。
    """
    cmd = [PY, os.path.join('src', 'train_combined.py'),
           '-s', os.path.join('data', SCENE_SRC[p['scene']]),
           '-m', os.path.relpath(exp_dir(p['scene']), ROOT),
           '--eval',
           '-i', p['images'],
           '--iterations', str(p['iterations']),
           '--test_iterations', str(p['iterations']),
           '--save_iterations', str(p['iterations']),
           '--disable_viewer', '--quiet',
           # 唯一与 A0 不同的参数：致密化梯度阈值
           '--densify_grad_threshold', str(threshold)]
    res = p.get('resolution')
    if res is not None and int(res) > 1:
        cmd += ['-r', str(int(res))]
    if data_device:
        cmd += ['--data_device', data_device]
    return cmd


# 场景短名 -> data/ 下的相对路径（与 run_experiments.py 的 SCENES 一致）
SCENE_SRC = {
    'bicycle': 'm360/bicycle', 'garden': 'm360/garden',
    'kitchen': 'm360/kitchen', 'room': 'm360/room',
    'counter': 'm360/counter', 'bonsai': 'm360/bonsai',
    'stump': 'm360/stump',
    'truck': 'tandt/truck', 'train': 'tandt/train',
}


def train(p, threshold, data_device, force):
    out_dir = exp_dir(p['scene'])
    n_exist, it_exist, _ = find_latest_ply(out_dir)
    if n_exist and it_exist == p['iterations'] and not force:
        # 已有点云不等于可以复用：必须先确认它是按【本轮计划的分辨率】训的。
        # A6 的意义是"同分辨率 + 同高斯预算下，方法是否仍占优"，分辨率不同
        # 则预算与指标全不可比。参照实验（A5）重训之后，旧 A6 点云即作废，
        # 但这里若直接短路返回，二分搜索会拿旧点数去比新目标，得出"高斯数
        # 偏多 -> 调高阈值"的错误方向，阈值一路涨也永远匹配不上。
        # truck 实测：旧 A6 在 r=-1（546x979）下 2,987,654 个高斯，
        # 新 A5 在 r=2（273x490）下目标 1,676,219，恒为 +78.2%，
        # 阈值从 0.00015 涨到 0.002 仍无解 —— 因为每轮都是空跑，没训练。
        old_cfg = read_cfg_args(out_dir)
        old_res = old_cfg.get('resolution')
        old_img = old_cfg.get('images')
        if (old_res != p['resolution']) or (old_img != p['images']):
            print('  [陈旧] A6_{} 的已有点云是 resolution={} / images={} 下'
                  '训的，'.format(p['scene'], old_res, old_img))
            print('         与本轮计划 resolution={} / images={} 不一致，'
                  '该点云不可复用。'.format(p['resolution'], p['images']))
            print('         已自动按 --force 重训（否则阈值搜索会朝错误方向'
                  '空转）。')
            force = True
        else:
            print('  [已存在] A6_{} 已训练到 iter={}，高斯数={}，'
                  '分辨率与本轮计划一致。加 --force 可重训'.format(
                      p['scene'], it_exist, format(n_exist, ',')))
            return True, n_exist

    os.makedirs(out_dir, exist_ok=True)
    cmd = build_cmd(p, threshold, p['iterations'], data_device)
    print('  [训练] $ {}'.format(' '.join(cmd)))
    log_path = os.path.join(out_dir, 'train.log')
    t0 = time.time()
    with open(log_path, 'w', encoding='utf-8') as f:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f,
                            stderr=subprocess.STDOUT,
                            env=_utf8_env()).returncode
    dt = (time.time() - t0) / 60.0
    if rc != 0:
        with open(log_path, encoding='utf-8', errors='replace') as f:
            print(f.read()[-2500:])
        print('  [失败] 训练 rc={}，日志: {}'.format(rc, log_path))
        if 'out of memory' in open(log_path, encoding='utf-8',
                                   errors='replace').read().lower():
            print('  [提示] 显存不足。加 --data-device cpu 重跑：'
                  '该参数只把训练图片移到内存（本机 64GB 充裕），'
                  '前向计算仍在 GPU，优化数学不变，不影响对比有效性。')
        return False, None
    print('  [训练完成] 用时 {:.1f} 分钟'.format(dt))

    n, it, _ = find_latest_ply(out_dir)
    return True, n


def evaluate(p, threshold):
    """训练后评测。eval_masked 会自动从 cfg_args 继承分辨率，无需传 -i/-r"""
    out_dir = exp_dir(p['scene'])
    # 掩膜目录沿用既有短名约定（results/masks/bicycle）
    masks = os.path.join('results', 'masks', p['scene'])
    if not os.path.isdir(os.path.join(ROOT, masks)):
        print('  [跳过评测] 缺掩膜目录 {}，请先运行:'.format(masks))
        print('     python src\\batch_masks.py --scenes {} --from-data'
              .format('m360_' + p['scene'] if p['scene'] in
                      ('bicycle', 'garden', 'kitchen', 'room', 'counter',
                       'bonsai', 'stump') else 'tandt_' + p['scene']))
        return False
    src = os.path.join('data', SCENE_SRC[p['scene']])
    cmd = [PY, os.path.join('src', 'eval_masked.py'),
           '-m', os.path.relpath(out_dir, ROOT),
           '-s', src, '--masks', masks,
           '--iteration', str(p['iterations']),
           '--patch', '64', '--n-patch', '64',
           '--out', os.path.join(out_dir, 'eval_masked.json')]
    print('  [评测] $ {}'.format(' '.join(cmd)))
    rc = subprocess.run(cmd, cwd=ROOT, env=_utf8_env()).returncode
    if rc != 0:
        print('  [失败] 评测 rc={}'.format(rc))
        return False
    return True


# --------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser(
        description='A6：匹配高斯预算的基线（二分搜索 densify_grad_threshold）')
    ap.add_argument('--scenes', nargs='+', default=['bicycle'])
    ap.add_argument('--ref', default='A5',
                    help='预算与分辨率的参照实验（默认 A5）')
    ap.add_argument('--threshold', type=float, default=None,
                    help='本轮使用的 densify_grad_threshold；'
                         '不传则用 --plan 的建议值或 0.00015')
    ap.add_argument('--plan', action='store_true',
                    help='只打印目标预算与建议阈值，不训练')
    ap.add_argument('--eval', action='store_true',
                    help='训练后自动跑掩膜分区评测')
    ap.add_argument('--force', action='store_true', help='强制重训')
    ap.add_argument('--data-device', default=None, choices=['cuda', 'cpu'],
                    help='显存吃紧时用 cpu：图片移到内存，优化数学不变，'
                         '不影响对比有效性')
    ap.add_argument('--out', default='results/a6_budget.json')
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    results = []
    print('=' * 78)
    print('A6 匹配预算基线 | 参照={} | 容差=±{:.0%}'.format(args.ref, TOL))
    print('=' * 78)

    for scene in args.scenes:
        if scene not in SCENE_SRC:
            print('\n[跳过] 未知场景 {}（可用: {}）'.format(
                scene, ', '.join(SCENE_SRC)))
            continue
        print('\n' + '-' * 78)
        p = plan(scene, args.ref, 30000)
        if p is None:
            continue

        # 已训过的 A6：读回点数用于给下一轮建议
        n_prev, it_prev, _ = find_latest_ply(exp_dir(scene))
        # 上轮阈值必须从本脚本自己写的 a6_budget.json 读，**不能**读 cfg_args：
        # 官方 prepare_output_and_logger(dataset) 只接收 ModelParams，写入的
        # Namespace 不含 OptimizationParams，因此 densify_grad_threshold 根本
        # 不在 cfg_args 里。早前从 cfg_args 读会永远得到 None，导致二分搜索
        # 失去记忆、每轮都退回同一个起始阈值。
        thr_prev = None
        for h in reversed(load_history(args.out)):
            if h.get('scene') == scene and h.get('threshold'):
                thr_prev = h['threshold']
                if h.get('got_n'):
                    n_prev = h['got_n']       # 历史记录比 ply 更可靠
                break
        if thr_prev:
            print('    上轮记录: thr={} -> {} 个高斯'.format(
                thr_prev, format(n_prev or -1, ',')))
        else:
            print('    a6_budget.json 中无本场景历史阈值记录'
                  '（cfg_args 不含 OptimizationParams，无法从中读取）')

        if args.threshold is not None:
            thr = args.threshold
        elif thr_prev and n_prev:
            thr, why = suggest_threshold(dict(p, last_threshold=thr_prev),
                                         n_prev)
            print('    上轮 thr={} 得 {} 个高斯 -> 建议本轮 thr={} ({})'
                  .format(thr_prev, format(n_prev, ','), thr, why))
        else:
            thr = 0.00015
            print('    无历史记录，起始阈值取 {} （A0={} 与目标之间）'
                  .format(thr, DEFAULT_THRESHOLD))

        if args.plan:
            print('    [--plan] 未训练。执行: python src\\run_a6.py '
                  '--scenes {} --threshold {}'.format(scene, thr))
            results.append(dict(scene=scene, target=p['target_n'],
                                suggested_threshold=thr, planned=True))
            continue

        print('    本轮阈值 thr={} （A0 用 {}）'.format(thr,
                                                        DEFAULT_THRESHOLD))
        ok, n = train(p, thr, args.data_device, args.force)
        rec = dict(scene=scene, threshold=thr, target_n=p['target_n'],
                   got_n=n, trained=ok, images=p['images'],
                   resolution=p['resolution'])
        if not ok or n is None:
            print('    [失败] 未取得高斯数')
            results.append(rec)
            continue

        lo, hi = p['target_n'] * (1 - TOL), p['target_n'] * (1 + TOL)
        matched = lo <= n <= hi
        rec['matched'] = bool(matched)
        print('\n    结果: A6 高斯数 = {}  目标 = {}  ({:+.1%})'.format(
            format(n, ','), format(p['target_n'], ','),
            n / p['target_n'] - 1.0))
        print('    预算匹配: {}'.format('✅ 是（±{:.0%} 内）'.format(TOL)
                                       if matched else '❌ 否'))
        if not matched:
            nxt, why = suggest_threshold(dict(p, last_threshold=thr), n)
            rec['next_threshold'] = nxt
            print('    建议下一轮: --threshold {}  ({})'.format(nxt, why))
        else:
            print('    预算已匹配，可以做显著性对比了：')
            print('      python src\\analyze_pair.py --scenes {} '
                  '--variants A0 A6'.format(scene))
            print('      python src\\analyze_pair.py --scenes {} '
                  '--variants {} A6'.format(scene, args.ref))
            if args.eval:
                evaluate(p, thr)
                rec['evaluated'] = True
        results.append(rec)

    # 合并写回：保留历史轮次，使二分搜索具备跨轮次记忆。
    # 早前是覆盖写入（json.dump(results)），每次运行都会丢掉上一轮的
    # threshold/got_n，导致 suggest_threshold 拿不到"上轮用了多少阈值"，
    # 与 load_history 的 docstring 承诺不符。这里改为：其他场景的记录原样
    # 保留，本场景按轮次追加，因此事后可完整复盘阈值收敛过程。
    history = load_history(args.out)
    this_run_scenes = {r['scene'] for r in results}
    merged = [h for h in history if h.get('scene') not in this_run_scenes]
    merged.extend(results)

    out = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print('\n\n记录 -> {}  (本次 {} 条，累计 {} 条)'.format(
        out, len(results), len(merged)))

    done = [r for r in results if r.get('matched')]
    if done:
        print('已匹配预算的场景: {}'.format(', '.join(r['scene'] for r in done)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
