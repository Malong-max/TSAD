# -*- coding: utf-8 -*-
"""正式实验批量执行：训练 -> 掩膜分区评测

## 分辨率协议（与官方 full_eval.py 严格一致，否则指标无法与文献对比）

    Mip-NeRF360 室外 (bicycle/garden/stump/...)  -> -i images_4
    Mip-NeRF360 室内 (kitchen/room/counter/...)  -> -i images_2
    Tanks & Temples (truck/train)                -> 默认 images，不加 -i

官方 full_eval.py 只用 -i 切换分辨率目录，**不使用 -r**。之前计划里写的
`-r 2` 是错的：那会在 images_4 基础上再降一倍，得到的 PSNR 与任何已发表
表格都不可比。本脚本按官方协议配置。

已验证：官方 --eval 的 llffhold split 与 prepared 子集的 test.txt 完全一致
（bicycle 25 张、truck 32 张），因此主线实验与稀疏视角附加实验的测试集
相同，两组指标可以放进同一张表对比。

## 用法（在项目根目录 D:\\happy\\3DGS 下执行）

# 先看要跑什么、预计多久，不真的执行
python src/run_experiments.py --batch 1 --dry-run

# 跑第一批（核心对照）
python src/run_experiments.py --batch 1

# 跑全部批次
python src/run_experiments.py --batch all

# 只跑指定场景与消融
python src/run_experiments.py --scenes bicycle --variants A0 A3

# 已完成的实验自动跳过；想强制重跑加 --force
python src/run_experiments.py --batch 1 --force

## 显存说明（12GB）

按官方协议，bicycle/garden 用 images_4（约 1236px）、室内用 images_2
（约 1557px）、truck 用原图（1957px）。truck 在 12GB 上跑 30000 迭代
有 OOM 风险，故提供 --res-scale 降级：

    python src/run_experiments.py --scenes truck --res-scale 2

降级后 base 与 ours 使用**完全相同**的配置，组内对比依然有效，只是不能
与文献里 truck 的绝对数值直接对比。脚本会在结果 JSON 里记录实际配置。
"""
import os
import sys
import json
import time
import shutil
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

# --------------------------------------------------------------- 场景配置
# key: 场景短名
# src: 数据源目录（相对项目根）
# images: 官方协议的 images 子目录，None 表示用默认 images
# indoor: 仅用于备注，标记官方协议归属
# masks: 掩膜目录（相对项目根），None 表示尚未生成
SCENES = {
    'bicycle': dict(src='data/m360/bicycle', images='images_4',
                    indoor=False, masks='results/masks/bicycle'),
    'garden':  dict(src='data/m360/garden',  images='images_4',
                    indoor=False, masks='results/masks/garden'),
    'kitchen': dict(src='data/m360/kitchen', images='images_2',
                    indoor=True,  masks='results/masks/kitchen'),
    'room':    dict(src='data/m360/room',    images='images_2',
                    indoor=True,  masks='results/masks/room'),
    'truck':   dict(src='data/tandt/truck',  images=None,
                    indoor=False, masks='results/masks/truck'),
    # 对照场景：细长结构较少，用于说明方法不会损害普通场景
    'counter': dict(src='data/m360/counter', images='images_2',
                    indoor=True,  masks='results/masks/counter'),
    'bonsai':  dict(src='data/m360/bonsai',  images='images_2',
                    indoor=True,  masks='results/masks/bonsai'),
}

# --------------------------------------------------------------- 消融配置
# 每组是传给 train_combined.py 的额外开关。
# A0 不传 --ours_thin，走完全未经修改的官方代码路径。
#
# 注意 A3 的默认参数已含占比断路器（--thin_frac_cap 0.15 是 thin_combined
# 的默认值），所以只写 --ours_thin 就是"带断路器的完整方法"。
# A5 显式关闭断路器，用于证明断路器必要 —— 它是回应"提升是否只是多给了
# 高斯"这一质疑的直接证据：A5 会复现占比涨到 34%、高斯数 +34% 的失控行为，
# 若 A5 的双重差分不显著而 A3 显著，就说明断路器确实让方法回归了针对性。
VARIANTS = {
    'A0': dict(desc='3DGS 官方基线', flags=[]),
    'A1': dict(desc='仅逐高斯自适应阈值',
               flags=['--ours_thin', '--thin_grad_scale', '1.0',
                      '--no_directional', '--no_keep_short']),
    'A2': dict(desc='仅细长感知（检测+定向分裂+降阈）',
               flags=['--ours_thin', '--ad_gamma', '0']),
    'A3': dict(desc='完整方法（含占比断路器）', flags=['--ours_thin']),
    'A4': dict(desc='全局阈值不区分细长（双侧）',
               flags=['--ours_thin', '--thin_grad_scale', '1.0',
                      '--no_directional', '--no_keep_short',
                      '--ad_two_sided']),
    'A5': dict(desc='完整方法但关闭断路器（复现占比失控，消融对照）',
               flags=['--ours_thin', '--thin_frac_cap', '0']),
}

# --------------------------------------------------------------- 批次
# 按"最快拿到核心证据"排序：先跑 P0 场景的 A0/A3 对照
BATCHES = {
    '1': dict(desc='核心对照：bicycle + truck 的 A0 vs A3',
              scenes=['bicycle', 'truck'], variants=['A0', 'A3']),
    '2': dict(desc='完整消融：bicycle + truck 的 A0-A5',
              scenes=['bicycle', 'truck'],
              variants=['A0', 'A1', 'A2', 'A3', 'A4', 'A5']),
    '3': dict(desc='扩展场景：garden/kitchen/room 的 A0 vs A3',
              scenes=['garden', 'kitchen', 'room'],
              variants=['A0', 'A3']),
    '4': dict(desc='扩展场景完整消融',
              scenes=['garden', 'kitchen', 'room'],
              variants=['A1', 'A2', 'A4', 'A5']),
    '5': dict(desc='对照场景（细长结构少）：counter/bonsai',
              scenes=['counter', 'bonsai'], variants=['A0', 'A3']),
}

# 单次 30000 迭代的粗略耗时估计（分钟），仅用于排期提示
EST_MIN = {'bicycle': 35, 'garden': 30, 'kitchen': 45, 'room': 50,
           'truck': 45, 'counter': 40, 'bonsai': 45}

DEFAULT_ITERS = 30000
DONE_MARKER_ITER = DEFAULT_ITERS


# --------------------------------------------------------------- 工具

def _utf8_env():
    """子进程强制 UTF-8 输出。

    中文 Windows 下子进程 stdout 默认 GBK，父进程按 UTF-8 读会乱码，
    导致基于日志文本的校验误报（冒烟阶段已踩过这个坑）。
    """
    return dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')


def exp_dir(scene, variant):
    return os.path.join('output', '{}_{}'.format(variant, scene))


def is_done(scene, variant, iters):
    """判断实验是否已完成：存在最终迭代的点云 + 评测 JSON"""
    d = os.path.join(ROOT, exp_dir(scene, variant))
    ply = os.path.join(d, 'point_cloud',
                       'iteration_{}'.format(iters), 'point_cloud.ply')
    ev = os.path.join(d, 'eval_masked.json')
    return os.path.exists(ply) and os.path.exists(ev)


def has_masks(scene):
    m = SCENES[scene]['masks']
    p = os.path.join(ROOT, m)
    if not os.path.isdir(p):
        return False
    return len([f for f in os.listdir(p) if f.endswith('.png')]) >= 10


def build_train_cmd(scene, variant, iters, res_scale, data_device=None):
    """构造训练命令

    data_device 是唯一"不改变结果、只改变显存占用"的降显存杠杆：
    官方默认 'cuda' 会把整个训练集的图片常驻显存；改为 'cpu' 后图片存放在
    内存（本机 64GB 充裕），前向计算仍全部在 GPU 上进行，优化数学完全不变。
    因此它与 --res-scale 不同：res-scale 会改变训练分辨率、使指标无法与文献
    对比，而 data_device 只影响显存占用，A0 与 A3 即便一个用 cuda 一个用 cpu
    也仍然可比。代价是每步多一次 H2D 拷贝，训练会慢一些。
    """
    cfg = SCENES[scene]
    out = exp_dir(scene, variant)
    cmd = [PY, os.path.join('src', 'train_combined.py'),
           '-s', cfg['src'], '-m', out,
           '--eval',
           '--iterations', str(iters),
           '--test_iterations', str(iters),
           '--save_iterations', str(iters),
           '--disable_viewer', '--quiet']
    if cfg['images']:
        cmd += ['-i', cfg['images']]
    # 仅在需要降级显存时才加 -r；默认严格遵循官方协议
    if res_scale and res_scale > 1:
        cmd += ['-r', str(res_scale)]
    if data_device:
        cmd += ['--data_device', data_device]
    cmd += VARIANTS[variant]['flags']
    return cmd, out


def build_eval_cmd(scene, variant, iters, res_scale, patch, n_patch):
    """构造掩膜评测命令（eval_masked 内部自带渲染，无需单独 render.py）"""
    cfg = SCENES[scene]
    out = exp_dir(scene, variant)
    cmd = [PY, os.path.join('src', 'eval_masked.py'),
           '-m', out, '-s', cfg['src'],
           '--masks', cfg['masks'],
           '--iteration', str(iters),
           '--patch', str(patch), '--n-patch', str(n_patch),
           '--out', os.path.join(out, 'eval_masked.json'),
           '--vis', os.path.join(out, 'vis')]
    if cfg['images']:
        cmd += ['-i', cfg['images']]
    if res_scale and res_scale > 1:
        cmd += ['-r', str(res_scale)]
    return cmd


def verify_effective(out_dir, variant):
    """校验 ours 组方法真的生效（防静默失效）

    只认纯 ASCII 哨兵与 UTF-8 写盘的 JSON 日志，不匹配中文。
    返回 (ok, message)
    """
    if variant == 'A0':
        # base 组必须完全没有 patch 痕迹
        lg = os.path.join(out_dir, 'thin_combined_log.json')
        if os.path.exists(lg):
            return False, 'A0 基线组出现了 thin_combined_log.json，被污染'
        return True, 'A0 干净（未安装 patch）'

    lg = os.path.join(out_dir, 'thin_combined_log.json')
    if not os.path.exists(lg):
        return False, '缺 thin_combined_log.json，方法可能未生效'
    try:
        with open(lg, encoding='utf-8') as f:
            d = json.load(f)
    except Exception as e:
        return False, '日志解析失败: {}'.format(e)

    if not d.get('installed'):
        return False, 'JSON 里 installed=False，patch 未真正装上'
    if d.get('n_split_events', 0) == 0:
        return False, 'split 事件为 0，致密化从未触发改动'
    last = d['split_log'][-1]

    # --- 断路器校验 ---
    # 关键区分：断路器只限制"谁获得降阈"(gate)，**不**限制 thin_all 这个
    # 形状事实。因为 keep_short 仍让细长高斯的子代保持细长，所以即使断路器
    # 在工作，thin_frac_all 也可能继续偏高。
    # 因此不能断言"占比必须低于 cap"（那是代码并不保证的假校验）。
    # 真正能证明断路器生效的三条证据：
    #   1. cfg 里的 cap 与该消融组的预期一致（开关真的传进去了）
    #   2. breaker_active 至少触发过一次（cap 真的被撞到过，不是空转）
    #   3. gated_frac 始终不超过 cap（放行量被压住了）
    # 至于断路器有没有用，要靠 A3 vs A5 的占比轨迹对比来回答，
    # 那是 analyze_pair / collect_results 的职责，不在这里下结论。
    cfg = d.get('cfg') or {}
    cap = cfg.get('thin_frac_cap')
    expect_cap = 0.0 if variant == 'A5' else 0.15
    if cap is None and cfg:
        # 有 cfg 快照但没有 thin_frac_cap 字段：这是断路器上线**之前**训练
        # 的结果，等价于"无断路器"，即新定义的 A5 行为。
        # 这类结果不该丢弃（bicycle 的那份花了约 1 小时），可以重命名为
        # A5_<scene> 直接当对照组用。只有 A5 才接受这种旧日志。
        if variant == 'A5':
            msg_break = ('cap 字段缺失：断路器上线前的旧版结果，'
                         '等价于 A5（无断路器），可直接复用')
        else:
            return False, ('日志无 thin_frac_cap 字段，是断路器上线前训练的'
                           '旧结果（等价于无断路器的 A5）。{} 组需要带断路器的'
                           '结果，请用当前代码重训；或把该目录改名为 A5_* '
                           '当对照组用'.format(variant))
    elif cap is None:
        msg_break = '（日志缺 cfg 快照，无法校验断路器配置）'
    elif abs(float(cap) - expect_cap) > 1e-9:
        return False, ('断路器配置与 {} 组预期不符：cfg.thin_frac_cap={} '
                       '预期={}，消融组可能被装错'.format(variant, cap,
                                                          expect_cap))
    else:
        msg_break = 'cap={}（与 {} 组预期一致）'.format(cap, variant)

    sl = d['split_log']
    n_active = sum(1 for r in sl if r.get('breaker_active'))
    gated = [r['gated_frac'] for r in sl if r.get('gated_frac') is not None]
    if not gated:
        # 旧版日志无 gated_frac 字段（断路器上线前跑的），提示重跑
        msg_break += ' | 日志无 gated_frac，是断路器上线前的旧结果，需重训'
    else:
        over = [g for g in gated if cap and g > cap + 1e-6]
        if over:
            return False, ('断路器放行量超限：gated_frac 最大 {:.4f} > cap {}'
                           '，出现 {} 次'.format(max(gated), cap, len(over)))
        if cap and cap > 0 and n_active == 0:
            # cap 开着却从未触发，说明占比一直没到上限 —— 不是错误，
            # 但意味着"断路器必要性"这个消融在本场景上没有证据
            msg_break += (' | 断路器从未触发（占比始终低于 cap {:.0%}），'
                          '本场景无法用它证明断路器必要性'.format(cap))
        elif cap and cap > 0:
            msg_break += (' | 断路器触发 {} 次，放行上限 {:.4f}'
                          .format(n_active, max(gated)))

    return True, ('installed=True | split {} 次 | 末次 iter={} '
                  '高斯总数={} 细长占比 {:.4f} | {}'.format(
                      d['n_split_events'], d['final_iteration'],
                      last.get('n_total', -1),
                      last.get('thin_frac_all', 0.0), msg_break))


# --------------------------------------------------------------- 执行

def run_one(scene, variant, args):
    """执行单个实验：训练 -> 校验生效 -> 评测"""
    tag = '{}_{}'.format(variant, scene)
    print('\n' + '=' * 68)
    print('[{}] {} | {}'.format(tag, VARIANTS[variant]['desc'], scene))
    print('=' * 68)

    out_abs = os.path.join(ROOT, exp_dir(scene, variant))

    if is_done(scene, variant, args.iters) and not args.force:
        ok, msg = verify_effective(out_abs, variant)
        if ok:
            print('  [跳过] 已完成且校验通过: {}'.format(msg))
            return True, 'skipped'
        print('  [重跑] 已完成但校验未通过: {}'.format(msg))

    if not has_masks(scene):
        print('  [跳过] 缺掩膜 {}，请先运行:'.format(SCENES[scene]['masks']))
        print('         python src/batch_masks.py --scenes {}'.format(
            _prepared_name(scene)))
        return False, 'no_masks'

    # --- 训练 ---
    cmd, out = build_train_cmd(scene, variant, args.iters, args.res_scale,
                               args.data_device)
    print('  [训练] $ {}'.format(' '.join(cmd)))
    os.makedirs(out_abs, exist_ok=True)
    log_path = os.path.join(out_abs, 'train.log')
    t0 = time.time()
    with open(log_path, 'w', encoding='utf-8') as f:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f,
                            stderr=subprocess.STDOUT,
                            env=_utf8_env()).returncode
    dt = (time.time() - t0) / 60.0
    if rc != 0:
        with open(log_path, encoding='utf-8', errors='replace') as f:
            print(f.read()[-3000:])
        print('  [失败] 训练 rc={}，日志: {}'.format(rc, log_path))
        return False, 'train_rc{}'.format(rc)
    print('  [训练完成] 用时 {:.1f} 分钟'.format(dt))

    # --- 校验方法生效 ---
    ok, msg = verify_effective(out_abs, variant)
    print('  [校验] {}'.format(msg))
    if not ok:
        # 方法未生效却继续评测，会把无效结果收进论文 —— 必须硬失败
        print('  [失败] 方法未生效，该实验作废，不进入评测。'
              '请检查 --ours_thin 是否传入、ad_start 是否过大。')
        return False, 'not_effective'

    # --- 评测 ---
    cmd = build_eval_cmd(scene, variant, args.iters, args.res_scale,
                         args.patch, args.n_patch)
    print('  [评测] $ {}'.format(' '.join(cmd)))
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, env=_utf8_env()).returncode
    if rc != 0:
        print('  [失败] 评测 rc={}'.format(rc))
        return False, 'eval_rc{}'.format(rc)
    print('  [评测完成] 用时 {:.1f} 分钟'.format((time.time() - t0) / 60.0))
    return True, 'done'


def _prepared_name(scene):
    """场景短名 -> prepared 目录名（batch_masks 用）"""
    for p in ('bicycle', 'garden', 'kitchen', 'room', 'counter', 'bonsai'):
        if scene == p:
            return 'm360_' + scene
    if scene in ('truck', 'train'):
        return 'tandt_' + scene
    return scene


def resolve_targets(args):
    """把 --batch / --scenes / --variants 解析成 (scene, variant) 列表"""
    if args.batch:
        batches = (list(BATCHES.keys()) if args.batch == 'all'
                   else args.batch.split(','))
        pairs = []
        for b in batches:
            if b not in BATCHES:
                print('未知批次: {}（可用: {}）'.format(
                    b, ', '.join(BATCHES)))
                sys.exit(1)
            spec = BATCHES[b]
            print('批次 {}: {}'.format(b, spec['desc']))
            for s in spec['scenes']:
                for v in spec['variants']:
                    if (s, v) not in pairs:
                        pairs.append((s, v))
        return pairs

    scenes = args.scenes or list(SCENES)
    variants = args.variants or ['A0', 'A3']
    for s in scenes:
        if s not in SCENES:
            print('未知场景: {}（可用: {}）'.format(s, ', '.join(SCENES)))
            sys.exit(1)
    for v in variants:
        if v not in VARIANTS:
            print('未知消融组: {}（可用: {}）'.format(v, ', '.join(VARIANTS)))
            sys.exit(1)
    return [(s, v) for s in scenes for v in variants]


def main():
    ap = argparse.ArgumentParser(description='3DGS 细长结构论文批量实验')
    ap.add_argument('--batch', default=None,
                    help='批次号（1-5）或 all；多个用逗号分隔')
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--variants', nargs='*', default=None,
                    help='消融组，默认 A0 A3')
    ap.add_argument('--iters', type=int, default=DEFAULT_ITERS)
    ap.add_argument('--res-scale', type=int, default=1,
                    help='额外降采样倍数。1=严格遵循官方协议；'
                         'truck 在 12GB 上 OOM 时可用 2。注意：这会改变训练'
                         '分辨率，指标将无法与文献绝对值对比（组内对比仍有效）')
    ap.add_argument('--data-device', default=None, choices=['cuda', 'cpu'],
                    help='训练图片张量的存放位置。默认不传该参数，即沿用官方'
                         '值 cuda（整个数据集常驻显存）。设为 cpu 可显著降低'
                         '显存占用：图片改存内存（本机 64GB 充裕），前向计算'
                         '仍全部在 GPU 上进行，优化数学完全不变，因此不影响'
                         '任何对比的有效性，代价是每步多一次主机到设备拷贝、'
                         '训练变慢。显存吃紧时应优先用本参数而非 --res-scale。')
    ap.add_argument('--patch', type=int, default=64,
                    help='掩膜局部指标的 patch 边长。实测 bicycle/truck '
                         '掩膜占比仅 0.67%%-2.6%%，patch=64 时掩膜内 patch '
                         '的细长像素占比是对照区的约 29 倍，区分度最好；'
                         'patch=128 富集度只有一半，32 则 LPIPS 特征退化')
    ap.add_argument('--n-patch', type=int, default=64,
                    help='每区域每视角采样的 patch 数')
    ap.add_argument('--force', action='store_true',
                    help='强制重跑已完成的实验')
    ap.add_argument('--dry-run', action='store_true',
                    help='只打印计划与预计耗时，不执行')
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    pairs = resolve_targets(args)
    if not pairs:
        print('没有要执行的实验。用 --batch 或 --scenes/--variants 指定。')
        return 1

    print('\n共 {} 个实验：'.format(len(pairs)))
    print('{:<10} {:<6} {:<28} {:<14} {}'.format(
        '实验', '消融', '说明', '分辨率', '掩膜'))
    print('-' * 84)
    est_total = 0
    for s, v in pairs:
        cfg = SCENES[s]
        res = cfg['images'] or 'images'
        if args.res_scale > 1:
            res += ' 再降 1/{}'.format(args.res_scale)
        est = EST_MIN.get(s, 40)
        est_total += est
        print('{:<10} {:<6} {:<28} {:<14} {}'.format(
            '{}_{}'.format(v, s), v, VARIANTS[v]['desc'], res,
            'OK' if has_masks(s) else '缺失'))
    print('\n预计训练总耗时约 {:.1f} 小时（不含评测，评测约为训练的 10%）'
          .format(est_total / 60.0))
    print('提示：truck 用原图 1957px，12GB 显存可能 OOM；'
          '若失败请加 --res-scale 2 重跑该场景')

    if args.dry_run:
        print('\n[--dry-run] 未执行任何训练。')
        return 0

    results = {}
    t_all = time.time()
    for i, (s, v) in enumerate(pairs, 1):
        print('\n>>> 进度 {}/{}'.format(i, len(pairs)))
        ok, status = run_one(s, v, args)
        results['{}_{}'.format(v, s)] = dict(
            scene=s, variant=v, ok=ok, status=status)

    # 汇总
    out_json = os.path.join(ROOT, 'results', 'experiments_run.json')
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({'config': vars(args), 'results': results,
                   'elapsed_min': round((time.time() - t_all) / 60.0, 1)},
                  f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 68)
    n_ok = sum(1 for r in results.values() if r['ok'])
    print('完成 {}/{} 个实验，总耗时 {:.1f} 分钟'.format(
        n_ok, len(results), (time.time() - t_all) / 60.0))
    print('=' * 68)
    for k, r in results.items():
        print('  {:<16} {}'.format(k, 'OK' if r['ok']
                                  else 'FAIL ({})'.format(r['status'])))
    print('\n运行记录 -> {}'.format(out_json))
    if n_ok:
        print('下一步：python src/collect_results.py  汇总论文表格')
    return 0 if n_ok == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
