# -*- coding: utf-8 -*-
"""LAS 对比基线的批量执行：训练 -> 生效校验 -> 掩膜分区评测

## 这一组要回答的问题

审稿意见：与其他专门解决细长结构的已有方法做横向对比，凸显我们的优势。

LAS（Long-Axis Split, Deng et al. CVPR 2026 Findings）是已发表的致密化方法里
与 TSAD 机制重叠度最高的一个：两者都让子高斯沿父高斯长轴排布、都只缩长轴。
因此这一组是**绕不开**的对比。

跑完后有三种可能，每一种都要如实写进论文：
    TSAD 优于 LAS  -> 细长判据 + 阈值调制 + 断路器确实有独立贡献，立论成立
    TSAD ≈ LAS     -> 我们的增量只是工程细节，必须重新考虑立论
    TSAD 劣于 LAS  -> 该对比基线更强，必须在论文里承认并讨论原因

不做这个对比、不在 related work 里区分 LAS，才是真正的新颖性风险。

## 与 A0 / TSAD 组的严格一致性

三组共用同一条命令行的其余部分，只有方法开关不同。为避免"人工传参出错"
这个历史上真实踩过的坑（早期评测口径错配就是分辨率靠人工传的），
本脚本**自动从参照组的 cfg_args 继承 images 与 resolution**：

    LAS 组的 -i / -r 来自 A2_<scene>/cfg_args，而不是命令行手填。

这样分辨率错配在结构上被排除，而不是靠小心避免。

## 用法（在项目根目录 D:\\happy\\3DGS 下执行）

:: 第一步：查看计划，确认继承到的分辨率（不训练，几秒钟）
python src\\run_las.py --scenes bicycle truck garden kitchen --plan

:: 第二步：smoke 验证代码正确性（patch 装上、LAS 触发、Rs/R0=0.8930、不崩）
python src\\run_las.py --scenes bicycle --smoke

:: 第三步：正式训练 + 评测
python src\\run_las.py --scenes bicycle truck garden kitchen

:: 已完成自动跳过；强制重跑加 --force
python src\\run_las.py --scenes bicycle --force

:: 第四步：预算匹配组（回应"TSAD 赢是否只因容量更多"）
::   起点阈值按实测反推 thr = 0.0002 * n_LAS / n_TSAD，预期 1-2 轮匹配
python src\\run_las.py --scenes bicycle --threshold 0.000133 --tag B1_las_bm

:: 显存放不下时加预算约束（偏离原文协议，脚本会提示必须在论文里声明）
python src\\run_las.py --scenes bicycle --budget 4000000

## 显存实测结论（2026-11-12，四场景全部跑完）

早期版本在这里预判"LAS 取代 clone+split、又没移植 Growth Control，
高斯数会显著高于 A0，有 OOM 风险" —— **这个预判是错的**，已按实测更正。

实测四个场景 LAS 的高斯数均**低于** TSAD(A2)，只有其 0.61–0.78 倍：
bicycle 2,418,557 / truck 770,297 / kitchen 1,101,225 / garden 2,570,322。
分辨率最高的 garden 也未 OOM，全程未启用 --budget。

原因是预判时漏了一点：原版 ADC 有 split 和 clone **两条**增殖路径，
LAS 把 clone 整个砍掉、只留"沿长轴分成 2 个"。砍掉一条路径后，总增长
反而慢于"保留 split+clone 再叠加细长调制"的 TSAD。

## smoke 的作用（不要指望它预测 OOM）

smoke 只跑 700 迭代，仅触发 2 次致密化（全程约 144 次），
而致密化持续到 iter 15000 —— 高斯数主要在 700~15000 之间增长，
smoke 覆盖不到，**无法据此预测全量 OOM 风险**。

smoke 的真正价值是验证代码正确性：patch 装上、LAS 触发、
Rs/R0 == 0.8930、不崩、退出码 0。要验证 OOM 就直接完整跑
渲染尺寸最小的 bicycle，它能跑完再跑 garden。
"""
import os
import sys
import json
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

sys.path.insert(0, HERE)

# 场景表与评测命令构造：复用主线实验的定义，保证口径完全一致。
# 绝不在本文件里重写一份 SCENES —— 两份表迟早会不同步。
from run_experiments import (SCENES, _utf8_env, has_masks, build_eval_cmd)
# cfg_args 继承与 ply 点数读取：复用 A6 预算匹配组的实现。
# A6 正是靠这套机制解决了分辨率错配问题，这里同样用它。
from run_a6 import read_cfg_args, find_latest_ply, ply_vertex_count

VARIANT = 'B1_las'          # 输出目录前缀，与 A0..A6 并列
# 参照组必须是 A2 = 论文主张的 TSAD（细长感知，ad_gamma=0 即禁用逐高斯阈值）。
# **不是 A3**：A3 是 Full variant = TSAD + 逐高斯自适应阈值（ad_gamma=0.5），
# 论文 Table 5/S7 里它与 TSAD 是并列的两个条件，不是主方法。
# 用 A3 当参照会拿 LAS 去比 Full variant 而非 TSAD，对比对象就错了；
# 而且 A3（Full variant）在 garden 上根本没跑过（Table S7 里 garden 只有
# TSAD 与 No breaker），所以 A3_garden 目录不存在，会导致 garden 被静默跳过。
# A2 四场景齐全（Table 5 中 bicycle/truck/kitchen/garden 均有 TSAD 行）。
REF_VARIANT = 'A2'
SMOKE_ITERS = 700           # 600 步触发第一次致密化，700 足够看到增长趋势
DEFAULT_ITERS = 30000
# 理论校验值：d = 0.45*L0 时 Rs/R0 = sqrt(1-0.45^2) = 0.893030
EXPECT_RS_RATIO = 0.893030


# 预算匹配容差，与 A6（run_a6.py）保持一致：±5%
BUDGET_TOL = 0.05


def las_dir(scene, tag=None):
    """LAS 组输出目录。

    tag 用于区分同一场景的不同 LAS 配置。默认的 B1_las 是原文协议
    （官方阈值 0.0002，不限预算）；预算匹配组用 --tag 指定别的名字，
    例如 B1_las_bm，这样两组结果互不覆盖 —— 预算匹配需要多轮试阈值，
    若都写进同一个目录，第二轮会把第一轮覆盖掉，无法回溯。
    """
    return os.path.join('output', '{}_{}'.format(tag or VARIANT, scene))


def ref_dir(scene):
    return os.path.join('output', '{}_{}'.format(REF_VARIANT, scene))


def resolve_config(scene):
    """从参照组继承 images 与 resolution，并读取参照组的高斯数。

    返回 dict，或 None（参照组缺失时）。参照组必须已训练完成，因为我们要
    与它同分辨率；否则 LAS 组的指标无法与 TSAD 组直接比较。
    """
    rd = os.path.join(ROOT, ref_dir(scene))
    cfg = read_cfg_args(rd)
    if not cfg:
        return None
    n_ref, it_ref, ply = find_latest_ply(rd)
    return {
        'scene': scene,
        'src': SCENES[scene]['src'],
        'masks': SCENES[scene]['masks'],
        'images': cfg.get('images') or 'images',
        'resolution': cfg.get('resolution', -1),
        'ref_gaussians': n_ref,
        'ref_iteration': it_ref,
    }


def build_train_cmd(p, iters, budget, data_device, threshold=None, tag=None):
    """构造 LAS 训练命令。images / resolution 全部取自参照组的 cfg_args。

    threshold：官方 densify_grad_threshold，默认 None 表示不传（用官方
    默认 0.0002，即原文协议）。预算匹配组要调低它来增加高斯数。
    该参数由 train_las.py 的 parse_known_args 原样透传给官方 train.py，
    LAS patch 内的 selected = padded_grad >= max_grad 会直接吃到它，
    因此不需要改算子代码。
    """
    out = las_dir(p['scene'], tag)
    cmd = [PY, os.path.join('src', 'train_las.py'),
           '-s', p['src'], '-m', out,
           '--ours_las',
           '--eval',
           '-i', p['images'],
           '--iterations', str(iters),
           '--test_iterations', str(iters),
           '--save_iterations', str(iters),
           '--disable_viewer', '--quiet']
    res = p.get('resolution')
    # resolution == -1 表示官方默认（不降采样），此时不能传 -r
    if res is not None and int(res) > 1:
        cmd += ['-r', str(int(res))]
    if threshold:
        cmd += ['--densify_grad_threshold', '{:.8f}'.format(float(threshold))]
    if budget:
        cmd += ['--las_budget', str(int(budget))]
    if data_device:
        cmd += ['--data_device', data_device]
    return cmd, out


def verify_las(out_dir, iters):
    """校验 LAS 真的生效，且几何比值符合原文公式。

    三道关卡，任一不过就说明这组结果不可用：
      1. las_log.json 存在且 installed=True
      2. LAS 至少触发过一次（否则等价于没装 patch）
      3. Rs/R0 实测比值 == 0.8930（否则算子实现或参数传错了）
    只认纯 ASCII 哨兵与 UTF-8 写盘的 JSON，不匹配中文（GBK 控制台会乱码）。
    """
    lg = os.path.join(out_dir, 'las_log.json')
    if not os.path.exists(lg):
        return False, '缺 las_log.json，LAS 可能未生效'
    try:
        with open(lg, encoding='utf-8') as f:
            d = json.load(f)
    except Exception as e:
        return False, 'las_log.json 解析失败: {}'.format(e)

    if not d.get('installed'):
        return False, 'JSON 里 installed=False，patch 未真正装上'
    if d.get('n_las_events', 0) == 0:
        return False, 'LAS 事件为 0，致密化从未触发，本组等价于 A0，实验作废'

    cfg = d.get('cfg') or {}
    if cfg.get('las_d_frac') is not None and abs(
            float(cfg['las_d_frac']) - 0.45) > 1e-9:
        return False, ('d_frac={} 与原文 0.45 不符，'
                       '复现偏离了原文协议'.format(cfg['las_d_frac']))
    if cfg.get('las_opacity_frac') is not None and abs(
            float(cfg['las_opacity_frac']) - 0.6) > 1e-9:
        return False, ('opacity_frac={} 与原文 0.6 不符，'
                       '复现偏离了原文协议'.format(cfg['las_opacity_frac']))

    log = d['las_log']
    ratios = [r['Rs_over_R0'] for r in log if r.get('Rs_over_R0')]
    if ratios:
        worst = max(abs(r - EXPECT_RS_RATIO) for r in ratios)
        if worst > 0.02:
            return False, ('Rs/R0 实测偏离理论值 0.8930 达 {:.4f}，'
                           'LAS 尺度公式未按预期工作'.format(worst))
    else:
        worst = float('nan')

    last = log[-1]
    return True, ('installed=True | LAS 触发 {} 次 | 末次 iter={} '
                  '高斯总数={} | Rs/R0 最大偏差 {:.4f}（理论 0.8930）'.format(
                      d['n_las_events'], d['final_iteration'],
                      last.get('n_after', -1), worst))


def growth_report(scene, p, out_rel=None):
    """LAS 组 vs 参照组的高斯数对比 —— 容量混淆的直接证据。

    这是横向对比表里必须报告的一列。若 LAS 组高斯数远多于 TSAD 组，
    则质量差异可能只是容量效应，必须结合预算匹配的思路讨论。

    out_rel 允许 smoke 模式传入自己的输出目录；不传则用正式目录。
    早期版本硬编码 las_dir(scene)，smoke 时会去正式目录找点云、
    找不到就静默不输出，看起来像"没有增长报告"，其实是找错了地方。
    """
    out = os.path.join(ROOT, out_rel or las_dir(scene))
    n_las, it, _ = find_latest_ply(out)
    n_ref = p.get('ref_gaussians')
    ref_it = p.get('ref_iteration')
    if not n_las:
        return None
    lines = ['  LAS 高斯数      = {:,} (iter {})'.format(n_las, it)]

    # 只有当 LAS 与参照组都跑到各自的最终迭代时，两者的高斯数才可比。
    # smoke 模式下 LAS 只跑到 700 步，而参照组是 30000 步的最终值 —— 拿
    # 中间态除以完成态得到的比值毫无意义（会得出"LAS 容量更省"这种假结论，
    # 实际上 smoke 才触发 2 次致密化，根本还没开始增长）。
    comparable = (ref_it is not None and it is not None and int(it) == int(ref_it))
    if n_ref:
        lines.append('  TSAD({}) 高斯数 = {:,} (iter {})'.format(
            REF_VARIANT, n_ref, ref_it if ref_it is not None else '?'))
        if comparable:
            ratio = n_las / n_ref
            lines.append('  LAS / TSAD      = {:.3f}x{}'.format(
                ratio,
                '  <- LAS 用了更多容量，质量差异需结合容量讨论'
                if ratio > 1.05 else
                ('  <- LAS 容量更省' if ratio < 0.95 else '  <- 容量相当')))
        else:
            lines.append('  LAS / TSAD      = 不可比（LAS 仅到 iter {}，'
                         '参照组是 iter {} 的最终值）'.format(it, ref_it))
            lines.append('  注：此 LAS 数为中间值，不能据此判断容量多寡或 '
                         'OOM 风险；要看增长趋势请查 las_log.json 的 '
                         'n_after 轨迹')
    else:
        lines.append('  TSAD({}) 高斯数 = 未知（参照组点云缺失）'.format(
            REF_VARIANT))
    return '\n'.join(lines)


def budget_match_report(n_las, n_target, threshold):
    """判断预算匹配组是否达标，并用二分法建议下一个阈值。

    与 run_a6.py 的 suggest_threshold 同一套逻辑：高斯数随阈值单调递减，
    因此偏离方向是确定的（偏多则调高阈值，偏少则调低），可以收敛。

    返回 (matched, message, next_threshold_or_None)。
    """
    if not n_las or not n_target:
        return False, '缺 LAS 或参照组高斯数，无法判定匹配', None

    ratio = n_las / float(n_target)
    dev = abs(ratio - 1.0)
    matched = dev <= BUDGET_TOL

    base = '当前阈值 {:.6f} -> LAS {:,} / TSAD {:,} = {:.3f}x（偏差 {:.1%}）'.format(
        threshold, n_las, n_target, ratio, dev)

    if matched:
        return True, base + '  ✅ 在 ±{:.0%} 容差内，预算匹配成功'.format(
            BUDGET_TOL), None

    # 反比外推：n ≈ k/thr  =>  thr_next = thr * n_got / n_target
    guess = threshold * n_las / float(n_target)
    # 外推可能过冲，向当前阈值方向收缩一半，保守一点（与 A6 一致）
    guess = threshold + 0.5 * (guess - threshold)
    # 阈值搜索区间与 A6 一致
    guess = max(0.00002, min(0.0002, guess))

    if n_las > n_target * (1 + BUDGET_TOL):
        direction = '高斯数偏多 -> 需调高阈值（减少分裂）'
        guess = max(guess, threshold)      # 只能往上走
    else:
        direction = '高斯数偏少 -> 需调低阈值（增加分裂）'
        guess = min(guess, threshold)      # 只能往下走

    return False, (base + '  ❌ 未匹配：' + direction +
                   '；反比外推 thr*n_got/target={:.6f}，向当前值收缩一半'
                   .format(threshold * n_las / float(n_target))), round(guess, 8)


def run_cmd(cmd, tag, log_path):
    print('\n[{}] $ {}'.format(tag, ' '.join(cmd)))
    t0 = time.time()
    with open(log_path, 'w', encoding='utf-8') as lf:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                              env=_utf8_env())
    dt = time.time() - t0
    print('[{}] 退出码 {} | 耗时 {:.1f} 分钟 | 日志 {}'.format(
        tag, proc.returncode, dt / 60.0, log_path))
    return proc.returncode == 0


def run_one(p, args):
    scene = p['scene']
    # out_tag 区分同一场景的不同 LAS 配置（原文协议组 vs 预算匹配组），
    # 避免预算匹配多轮试阈值时把已有结果覆盖掉。
    out_tag = args.tag
    tag = '{}_{}'.format(out_tag or VARIANT, scene)
    iters = SMOKE_ITERS if args.smoke else args.iters
    out_rel = las_dir(scene, out_tag)
    out_abs = os.path.join(ROOT, out_rel)

    print('\n' + '=' * 70)
    print('LAS 对比组 | 场景 {} | {} 迭代'.format(scene, iters))
    print('  数据源     = {}'.format(p['src']))
    print('  images     = {}   <- 继承自 {}_{}'.format(
        p['images'], REF_VARIANT, scene))
    print('  resolution = {}   <- 继承自 {}_{}'.format(
        p['resolution'], REF_VARIANT, scene))
    print('  阈值       = {}'.format(
        '{:.6f}（预算匹配搜索中）'.format(args.threshold)
        if args.threshold else '官方默认 0.0002（原文协议）'))
    print('  输出目录   = {}'.format(out_rel))
    print('=' * 70)

    if not has_masks(scene):
        print('  [跳过] 掩膜目录缺失或不足 10 张，无法做分区评测。'
              '先跑 batch_masks.py 生成 {}'.format(p['masks']))
        return {'scene': scene, 'status': 'skip_no_masks'}

    # ---- 已完成检测 ----
    ply_path = os.path.join(out_abs, 'point_cloud',
                            'iteration_{}'.format(iters), 'point_cloud.ply')
    ev_path = os.path.join(out_abs, 'eval_masked.json')
    if (not args.force and not args.smoke
            and os.path.exists(ply_path) and os.path.exists(ev_path)):
        print('  [跳过] 已存在 iter={} 的点云与评测结果'.format(iters))
        ok, msg = verify_las(out_abs, iters)
        print('  生效校验: {} | {}'.format('PASS' if ok else 'FAIL', msg))
        cached = {'scene': scene, 'status': 'cached', 'verified': ok,
                  'detail': msg, 'tag': out_tag or VARIANT,
                  'threshold': args.threshold}
        n_c, _, _ = find_latest_ply(out_abs)
        cached['n_gaussians'] = n_c
        # 缓存分支也要重报预算匹配结论：否则达标的那一轮跑完，第二次
        # 再运行会走这里直接返回，看起来像"没有任何匹配信息"。
        if args.threshold and n_c and p.get('ref_gaussians'):
            matched, mmsg, nxt = budget_match_report(
                n_c, p['ref_gaussians'], args.threshold)
            print('  ' + mmsg)
            cached['budget_matched'] = matched
            cached['target_gaussians'] = p['ref_gaussians']
            if nxt is not None:
                cached['next_threshold'] = nxt
        return cached

    # smoke 组不要污染正式目录
    if args.smoke:
        out_rel = os.path.join('output', '_smoke_las_{}'.format(scene))
        out_abs = os.path.join(ROOT, out_rel)

    cmd, _ = build_train_cmd(p, iters, args.budget, args.data_device,
                             threshold=args.threshold, tag=out_tag)
    # smoke 时改写输出目录
    if args.smoke:
        i = cmd.index('-m')
        cmd[i + 1] = out_rel
    log_path = os.path.join(ROOT, 'results', '{}.log'.format(tag))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    if not run_cmd(cmd, tag, log_path):
        print('  [失败] 训练非零退出，日志尾部：')
        try:
            tail = open(log_path, encoding='utf-8',
                        errors='replace').read()[-2000:]
            print('  ' + '\n  '.join(tail.strip().split('\n')[-25:]))
        except Exception:
            pass
        return {'scene': scene, 'status': 'train_failed'}

    # ---- 生效校验（smoke 也要校验，这正是 smoke 的目的）----
    ok, msg = verify_las(out_abs, iters)
    print('  生效校验: {} | {}'.format('PASS' if ok else 'FAIL', msg))
    if not ok:
        return {'scene': scene, 'status': 'not_effective', 'detail': msg}

    gr = growth_report(scene, p, out_rel)
    if gr:
        print(gr)

    if args.smoke:
        n, it, _ = find_latest_ply(out_abs)
        print('\n  [SMOKE 结论] {} 迭代后存盘点云高斯数 = {:,}'.format(
            iters, n or 0))
        print('  （生效校验里的"高斯总数"是致密化后、剪枝前的瞬时值，'
              '比存盘值大，两者不同是正常的）')
        print('  smoke 的真正目的是验证代码正确：patch 装上、LAS 触发、'
              'Rs/R0=0.8930、不崩、退出码 0 —— 已由上面的生效校验确认。')
        print('  ⚠️ smoke 只跑到 iter {}，仅触发极少数次致密化，'
              '无法据此预测全量 OOM 风险：'.format(iters))
        print('     致密化持续到 iter 15000，高斯数主要在 700~15000 '
              '之间增长，smoke 覆盖不到。')
        print('  要验证 OOM，直接完整跑渲染尺寸最小的 bicycle：')
        print('     python src\\run_las.py --scenes bicycle')
        print('     bicycle 能跑完、高斯数在显存内，再跑 garden'
              '（分辨率最高、最危险，务必放最后）。')
        return {'scene': scene, 'status': 'smoke_ok', 'n_gaussians': n,
                'verified': ok}

    # ---- 评测 ----
    # eval_masked 会自动从 cfg_args 继承分辨率，无需再传 -i/-r。
    # build_eval_cmd 内部用 exp_dir(scene, variant) 拼目录，
    # 传 out_tag（默认 VARIANT）恰好得到本轮的输出目录，与 las_dir() 一致，
    # 因此不需要事后逐字段改写路径（那样容易漏改一处就写到别的目录）。
    ev_cmd = build_eval_cmd(scene, out_tag or VARIANT, iters, None,
                            args.patch, args.n_patch)
    assert ev_cmd[ev_cmd.index('-m') + 1] == out_rel, \
        '评测目录 {} 与训练目录 {} 不一致，请检查 exp_dir 命名'.format(
            ev_cmd[ev_cmd.index('-m') + 1], out_rel)
    ev_log = os.path.join(ROOT, 'results', '{}_eval.log'.format(tag))
    if not run_cmd(ev_cmd, tag + '_eval', ev_log):
        print('  [失败] 评测非零退出')
        return {'scene': scene, 'status': 'eval_failed', 'verified': ok}

    n, _, _ = find_latest_ply(out_abs)
    print('  [完成] {} | 高斯数 {:,}'.format(scene, n or 0))

    result = {'scene': scene, 'status': 'ok', 'n_gaussians': n,
              'verified': ok, 'detail': msg, 'tag': out_tag or VARIANT,
              'threshold': args.threshold}

    # ---- 预算匹配判定（仅 --threshold 模式）----
    if args.threshold and p.get('ref_gaussians'):
        matched, mmsg, nxt = budget_match_report(
            n, p['ref_gaussians'], args.threshold)
        print('  ' + mmsg)
        result['budget_matched'] = matched
        result['target_gaussians'] = p['ref_gaussians']
        if nxt is not None:
            result['next_threshold'] = nxt
            print('\n  下一轮建议阈值：{:.6f}'.format(nxt))
            print('  python src\\run_las.py --scenes {} --threshold {:.6f} '
                  '--tag {} --force'.format(scene, nxt, out_tag or VARIANT))
            print('  （--force 是因为输出目录已存在上一轮的点云，'
                  '不加会被当成"已完成"跳过）')
        else:
            print('  预算匹配已达标，可跑对比：')
            print('  python src\\analyze_pair.py --scenes {} '
                  '--variants {} {}'.format(
                      scene, out_tag or VARIANT, REF_VARIANT))
    return result


def main():
    ap = argparse.ArgumentParser(
        description='LAS 对比基线批量执行（分辨率自动继承自 A2=TSAD 参照组）')
    ap.add_argument('--scenes', nargs='+',
                    default=['bicycle', 'truck', 'garden', 'kitchen'],
                    help='场景列表，默认论文主表四个场景')
    ap.add_argument('--iters', type=int, default=DEFAULT_ITERS)
    ap.add_argument('--smoke', action='store_true',
                    help='只跑 {} 迭代观察高斯数增长，不评测'.format(
                        SMOKE_ITERS))
    ap.add_argument('--budget', type=int, default=0,
                    help='高斯数上限，0=不限（原文协议）。启用即偏离原文，'
                         '必须在论文里声明')
    ap.add_argument('--data-device', default='cpu',
                    help='训练图片存放位置，cpu=省显存且不改优化数学')
    ap.add_argument('--patch', type=int, default=64)
    ap.add_argument('--n-patch', type=int, default=64)
    ap.add_argument('--force', action='store_true', help='强制重跑')
    ap.add_argument('--threshold', type=float, default=None,
                    help='预算匹配模式：把官方 densify_grad_threshold 从默认 '
                         '0.0002 调到此值，让 LAS 的高斯数涨到与 TSAD(A2) 相当'
                         '（±5%%）。跑完会报告是否匹配并建议下一轮阈值。'
                         '不传则为原文协议组（0.0002）')
    ap.add_argument('--tag', default=None,
                    help='输出目录前缀，默认 B1_las。预算匹配组请另起一个'
                         '（如 B1_las_bm），否则多轮试阈值会互相覆盖')
    ap.add_argument('--plan', action='store_true',
                    help='只打印计划与继承到的分辨率，不执行')
    args = ap.parse_args()

    if args.threshold and not args.tag:
        print('[警告] 预算匹配模式（--threshold）未指定 --tag，'
              '将写入默认目录 B1_las_<scene>，会覆盖已跑好的原文协议组结果。')
        print('       建议加 --tag B1_las_bm 以保留两组结果。')

    if args.budget:
        print('[警告] 启用了 --las_budget {}，这偏离了原文协议'
              '（原文靠 Growth Control 控预算）。'.format(args.budget))
        print('       若最终采用此配置，必须在论文实验设置里明确声明。')

    plans = []
    for s in args.scenes:
        if s not in SCENES:
            print('[跳过] {} 不在场景表中'.format(s))
            continue
        p = resolve_config(s)
        if p is None:
            print('[阻塞] {} 的参照组 {}_{} 缺 cfg_args，无法继承分辨率。'
                  '请先确认该组已训练完成。'.format(s, REF_VARIANT, s))
            continue
        plans.append(p)

    if not plans:
        print('\n没有可执行的场景。LAS 组必须与已完成的 {} 参照组同分辨率，'
              '请先确认参照组存在。'.format(REF_VARIANT))
        return 1

    print('\n' + '=' * 70)
    print('LAS 对比基线执行计划（分辨率继承自 {} 组）'.format(REF_VARIANT))
    print('=' * 70)
    for p in plans:
        print('  {:<9} images={:<10} resolution={:<3} 参照组高斯数={}'.format(
            p['scene'], p['images'], p['resolution'],
            '{:,}'.format(p['ref_gaussians']) if p['ref_gaussians'] else '未知'))
    est = sum({'bicycle': 40, 'truck': 50, 'garden': 35,
               'kitchen': 50}.get(p['scene'], 45) for p in plans)
    print('  预计总耗时约 {:.1f} 小时（LAS 高斯数更多，可能更久）'.format(
        est / 60.0))

    if args.plan:
        print('\n--plan 模式，不执行。去掉 --plan 即开始训练。')
        return 0

    results = []
    for p in plans:
        try:
            results.append(run_one(p, args))
        except KeyboardInterrupt:
            print('\n[中断] 用户终止')
            break
        except Exception as e:
            print('\n[异常] {}: {}'.format(type(e).__name__, e))
            results.append({'scene': p['scene'], 'status': 'exception',
                            'detail': str(e)})

    # ---- 汇总 ----
    out_json = os.path.join(ROOT, 'results', 'las_compare_summary.json')
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({'variant': args.tag or VARIANT,
                   'ref_variant': REF_VARIANT,
                   'iters': SMOKE_ITERS if args.smoke else args.iters,
                   'budget': args.budget,
                   'threshold': args.threshold,
                   'budget_tol': BUDGET_TOL,
                   'expect_rs_ratio': EXPECT_RS_RATIO,
                   'note': 'LAS = Deng et al., CVPR 2026 Findings, '
                           'arXiv:2508.12313；只移植 LAS 算子，'
                           '未移植 EAS/RAP/MU/GC，保留官方剪枝与官方学习率',
                   'results': results},
                  f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 70)
    print('汇总')
    print('=' * 70)
    for r in results:
        extra = ''
        if r.get('budget_matched') is not None:
            extra = '  预算匹配={}'.format(
                '✅' if r['budget_matched'] else '❌ 未达标')
            if r.get('next_threshold'):
                extra += '  下轮阈值={:.6f}'.format(r['next_threshold'])
        print('  {:<9} {:<16} {}{}'.format(
            r['scene'], r['status'],
            '高斯数 {:,}'.format(r['n_gaussians'])
            if r.get('n_gaussians') else r.get('detail', ''), extra))
    print('\n  -> {}'.format(out_json))
    ok_n = sum(1 for r in results
               if r['status'] in ('ok', 'smoke_ok', 'cached')
               and r.get('verified') is not False)
    print('  可用 {}/{} 个场景'.format(ok_n, len(results)))

    if ok_n == len(results) and not args.smoke:
        this_tag = args.tag or VARIANT
        scenes = ' '.join(r['scene'] for r in results)
        # 预算匹配未达标时不给对比命令 —— 此时两组容量不同，
        # 直接比质量会被审稿人质疑为容量效应，先按建议阈值重跑。
        pending = [r['scene'] for r in results
                   if r.get('budget_matched') is False]
        if args.threshold and pending:
            print('\n预算匹配尚未达标：{} 需按上面的建议阈值加 --force 重跑。'
                  .format(', '.join(pending)))
            print('达标后再跑对比，否则容量不一致、结论站不住。')
        else:
            print('\n下一步（对比 TSAD）：')
            print('  python src\\analyze_pair.py --scenes {} '
                  '--variants {} {}'.format(scenes, this_tag, REF_VARIANT))
            print('  Δ = {} − {}，正数代表 TSAD(A2) 更好'.format(
                REF_VARIANT, this_tag))
    return 0


if __name__ == '__main__':
    sys.exit(main())
