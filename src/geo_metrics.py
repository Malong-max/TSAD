# -*- coding: utf-8 -*-
"""细长结构的几何完整性指标：不依赖 PSNR 直接量化"断裂/消失"。

为什么需要它：STAGE 0 实测（results/curve_truck.json）表明，30000 迭代时
细长掩膜内 PSNR(24.18) 反而比强度匹配对照区(22.24) 高 1.94 dB，
且净差距随训练持续往负走（-0.78 dB/e-fold）。
但目视渲染结果，栏杆/辐条确实是断的、糊的。

两者不矛盾：细长结构只占 3.63% 像素，断一根栏杆造成的 MSE
远小于一片草地的纹理抖动。PSNR 在这个问题上就是失灵指标。

本模块改测几何：在 GT 与渲染图上分别做 LSD 线段检测，做位置匹配，
量化三件事——
  1. 召回率  GT 的线段有多少在渲染图上还找得到（消失）
  2. 完整度  匹配上的线段长度比 render/GT（变短）
  3. 断裂数  GT 一条线段在渲染图上碎成几段（断开）
这三项直接对应视觉退化，且与像素占比无关。
"""
import os
import sys
import json
import argparse

import numpy as np
import cv2

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, 'gaussian-splatting'))
sys.path.insert(0, _HERE)


def seg_len(s):
    return np.hypot(s[2] - s[0], s[3] - s[1])


def seg_angle(s):
    """线段方向角，归一到 [0,pi)"""
    a = np.arctan2(s[3] - s[1], s[2] - s[0])
    return a % np.pi


def point_seg_dist(px, py, s):
    """点到线段的距离（不是到直线）"""
    x1, y1, x2, y2 = s
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return np.hypot(px - x1, py - y1)
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / L2, 0.0, 1.0)
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def sample_along(s, step=2.0):
    """沿线段等距采样点，用于逐点判断"是否被覆盖\""""
    L = seg_len(s)
    n = max(int(L / step), 2)
    t = np.linspace(0.0, 1.0, n)
    return s[0] + (s[2] - s[0]) * t, s[1] + (s[3] - s[1]) * t, L


def covered_runs(flags):
    """把布尔覆盖序列切成连续段，返回每段长度（单位=采样点数）"""
    runs, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def detect_segs(gray, min_len_ratio=0.04):
    """LSD 线段检测。与 thin_struct.detect_lines 同参数，保证可比。"""
    h, w = gray.shape
    min_len = min_len_ratio * np.hypot(h, w)
    lsd = cv2.createLineSegmentDetector()
    res = lsd.detect(gray)
    if res is None or res[0] is None:
        return np.zeros((0, 4), np.float32)
    seg = res[0].reshape(-1, 4)
    keep = [s for s in seg if seg_len(s) >= min_len]
    return np.array(keep, np.float32).reshape(-1, 4)


def match_quality(gt_segs, rd_segs, tol=3.0, ang_tol=np.pi / 12,
                  step=2.0, min_run=3):
    """逐条 GT 线段评估它在渲染图里的命运。

    对 GT 线段等距采样，每个采样点若存在一条方向相近的渲染线段
    落在 tol 像素内，则视为该点被覆盖。由此得到：
      coverage  覆盖点比例        -> 完整度（越低=变短/糊掉）
      n_break   连续覆盖段的个数  -> 断裂数（>1 即断开）
      recalled  coverage>=0.5     -> 是否还找得到（否=消失）

    用"采样点+方向约束"而不是"端点距离配对"，是因为 3DGS 退化
    典型表现是一条栏杆碎成若干短段，端点配对会把它算成多条新线段、
    掩盖断裂；而覆盖率能自然反映"中间缺了一块"。

    min_run: 短于该点数的覆盖段视为噪声，不计入断裂数
    """
    rows = []
    if len(rd_segs):
        rd_ang = np.array([seg_angle(s) for s in rd_segs])
    for g in gt_segs:
        xs, ys, L = sample_along(g, step)
        ga = seg_angle(g)
        flags = np.zeros(len(xs), bool)
        if len(rd_segs):
            # 方向差异（考虑 pi 周期）在容差内的候选线段
            da = np.abs(rd_ang - ga)
            da = np.minimum(da, np.pi - da)
            cand = rd_segs[da <= ang_tol]
            for i, (px, py) in enumerate(zip(xs, ys)):
                for s in cand:
                    if point_seg_dist(px, py, s) <= tol:
                        flags[i] = True
                        break
        runs = [r for r in covered_runs(flags) if r >= min_run]
        cov = float(flags.mean())
        rows.append({
            'len': float(L),
            'coverage': cov,
            'n_break': max(len(runs) - 1, 0),
            'recalled': bool(cov >= 0.5),
        })
    return rows


def split_thin_vs_edge(gray, segs, iso_width=9, iso_ratio=0.55):
    """把 GT 线段分成"孤立细杆"和"大物体直边"两组。

    这是本脚本的对照设计，替代 eval_masked 里按梯度强度随机抽像素的
    control_mask。后者只配平了逐像素梯度强度，没配平空间结构：
    细长掩膜是沿线段的连续窄带，对照区是散落在草地里的随机散点。
    3DGS 用一个拉长的高斯就能拟合直线边缘，而孤立高频散点需要大量
    小高斯 —— 对照区天然更难，训练越久差距越大，这可能正是
    净差距持续往负走(-0.78 dB/e-fold)的真正原因。

    这里两组都是"线段"，空间结构同类、都用同一套几何指标衡量，
    差异只在"是否孤立细杆"。这才是干净的对照。
    """
    from thin_struct import filter_isolated_lines
    if not len(segs):
        z = np.zeros((0, 4), np.float32)
        return z, z
    thin = filter_isolated_lines(gray, segs, iso_width, iso_ratio)
    tk = {tuple(np.round(s, 2)) for s in thin}
    edge = np.array([s for s in segs
                     if tuple(np.round(s, 2)) not in tk],
                    np.float32).reshape(-1, 4)
    return thin, edge


def agg(rows):
    """一组线段的汇总指标"""
    if not rows:
        return {'n': 0, 'recall': float('nan'),
                'coverage': float('nan'), 'break_rate': float('nan'),
                'mean_len': float('nan')}
    cov = np.array([r['coverage'] for r in rows])
    brk = np.array([r['n_break'] for r in rows])
    return {
        'n': len(rows),
        'recall': float(np.mean([r['recalled'] for r in rows])),
        'coverage': float(cov.mean()),
        'break_rate': float((brk > 0).mean()),
        'mean_break': float(brk.mean()),
        'mean_len': float(np.mean([r['len'] for r in rows])),
    }


def eval_iteration(model, source, images_sub, iteration, resolution,
                   max_views=None, tol=3.0, min_len_ratio=0.04):
    """在一个存盘点上测几何指标，同时给出细长组与直边对照组"""
    from eval_masked import build_scene
    from gaussian_renderer import render
    import torch

    scene, gaussians, pipe, _ = build_scene(
        model, source, images_sub, iteration, resolution)
    bg = torch.tensor([0., 0., 0.], dtype=torch.float32, device='cuda')
    views = scene.getTestCameras()
    if max_views:
        views = views[:max_views]

    per_view, thin_rows, edge_rows = [], [], []
    with torch.no_grad():
        for view in views:
            out = render(view, gaussians, pipe, bg,
                         use_trained_exp=False, separate_sh=False)
            pred = out['render'].clamp(0, 1)
            gt = view.original_image[:3].clamp(0, 1).cuda()

            def to_gray(t):
                a = (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)

            g_gray, r_gray = to_gray(gt), to_gray(pred)
            gt_segs = detect_segs(g_gray, min_len_ratio)
            rd_segs = detect_segs(r_gray, min_len_ratio)
            thin, edge = split_thin_vs_edge(g_gray, gt_segs)

            tr = match_quality(thin, rd_segs, tol=tol)
            er = match_quality(edge, rd_segs, tol=tol)
            thin_rows += tr
            edge_rows += er
            per_view.append({
                'name': view.image_name,
                'n_gt': len(gt_segs), 'n_rd': len(rd_segs),
                'n_thin': len(thin), 'n_edge': len(edge),
                'thin': agg(tr), 'edge': agg(er),
            })

    a_t, a_e = agg(thin_rows), agg(edge_rows)
    return {
        'iteration': iteration,
        'resolution': resolution,
        'n_views': len(per_view),
        'thin': a_t,
        'edge': a_e,
        # 细长相对直边的劣势。为正说明细长结构确实更差 -> 方向一前提成立
        'd_recall': a_e['recall'] - a_t['recall'],
        'd_coverage': a_e['coverage'] - a_t['coverage'],
        'd_break_rate': a_t['break_rate'] - a_e['break_rate'],
        'per_view': per_view,
    }


def available_iters(model_path):
    pc = os.path.join(model_path, 'point_cloud')
    if not os.path.isdir(pc):
        return []
    out = []
    for d in os.listdir(pc):
        if d.startswith('iteration_'):
            try:
                out.append(int(d.split('_')[1]))
            except ValueError:
                pass
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description='细长结构几何完整性曲线')
    ap.add_argument('-m', '--model', required=True)
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('-r', '--resolution', type=int, default=-1,
                    help='必须与训练时的 -r 一致')
    ap.add_argument('--iters', type=int, nargs='*', default=None)
    ap.add_argument('--tol', type=float, default=3.0,
                    help='线段匹配容差（像素）')
    ap.add_argument('--max_views', type=int, default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    have = available_iters(args.model)
    if not have:
        raise SystemExit(f'{args.model} 下没有 point_cloud/iteration_*')
    iters = [i for i in (args.iters or have) if i in have]
    miss = sorted(set(args.iters or []) - set(have))
    if miss:
        print('跳过未保存的迭代:', miss)
    print('将评测:', iters)

    recs = []
    for it in iters:
        r = eval_iteration(args.model, args.source, args.images, it,
                           args.resolution, args.max_views, args.tol)
        recs.append(r)
        t, e = r['thin'], r['edge']
        print(f'iter {it:>6} | 细长 n={t["n"]:<5} 召回={t["recall"]:.3f} '
              f'完整={t["coverage"]:.3f} 断裂率={t["break_rate"]:.3f}'
              f' | 直边 n={e["n"]:<5} 召回={e["recall"]:.3f} '
              f'完整={e["coverage"]:.3f} 断裂率={e["break_rate"]:.3f}')

    print('\n{:>8} {:>9} {:>9} {:>9} {:>10} {:>10}'.format(
        '迭代', '细长召回', '直边召回', 'Δ召回', '细长完整', 'Δ完整'))
    for r in recs:
        print('{:>8} {:>9.3f} {:>9.3f} {:>+9.3f} {:>10.3f} {:>+10.3f}'.format(
            r['iteration'], r['thin']['recall'], r['edge']['recall'],
            r['d_recall'], r['thin']['coverage'], r['d_coverage']))

    if len(recs) >= 3:
        x = np.log([r['iteration'] for r in recs])
        print()
        for k in ('d_recall', 'd_coverage', 'd_break_rate'):
            y = np.array([r[k] for r in recs])
            print(f'{k:<14} 斜率 {np.polyfit(x, y, 1)[0]:+.4f}/e-fold  '
                  f'末值 {y[-1]:+.4f}')
        print('\nΔ 为正 = 细长结构比同类直边更差（方向一前提成立）')
        print('Δ 接近 0 或为负 = 细长结构没有特殊劣势，须再次换立论')

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(recs, f, ensure_ascii=False, indent=2)
        print('->', args.out)


if __name__ == '__main__':
    main()
