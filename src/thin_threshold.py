"""A1 的信度检验：thin_recall 掉的那 12.6~18 个点，是重建质量还是阈值效应。

为什么必须查：E3 实测渲染图在 GT 脊位置上的峰值对比度保留 92~97%、
半高宽只膨胀 2~5%、等效模糊 sigma 仅 0.09~0.22。线既没被擦掉也没被明显糊掉。
可 thin_recall 掉了 12.6~18 个点。而 MIN_RIDGENESS=0.02 是**固定**阈值，
GT 脊的 ridgeness 中位数只有 0.059（3 倍），分布下尾紧贴阈值 ——
那么微小的对比度衰减就能把一大批脊推过阈值，recall 的跌幅会被阈值放大。
若真如此，A1 的"+3 个点"门槛就没有稳定含义（换个阈值差距完全不同）。

两组对照，缺一组无法归因：
  A 阈值扫描   在 0.5x~3x MIN_RIDGENESS 上重算 thin/edge recall。
               差距若随阈值剧烈变化，A1 不可靠。
  B 受控衰减   把 **GT 自己**按已知系数 k 衰减对比度当作"渲染图"，
               k 取 E3 实测的保留率附近。这组没有任何结构误差 ——
               纯粹是对比度衰减。若 k=0.95 就能复现 recall 的跌幅，
               那 recall 的下降可由衰减单独解释，与结构重建无关。
               k=1.0 必须给 recall=1.0，是流程的信度上界。
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_REPO = os.path.join(os.path.dirname(_HERE), 'gaussian-splatting')

import ridge_thin as RT  # noqa: E402
from geo_thin import dilate, mask_scores, available_iters  # noqa: E402

THRS = (0.01, 0.015, 0.02, 0.03, 0.04, 0.06)
# 下界从 0.90 放到 0.75：plantFam 实测 amp_keep 只有 0.785，落在原网格外，
# 它的"衰减可解释比例"无法界定（2026-10-06）。旧的 5 个 k 全部保留，
# 这样已跑过的 4 个场景不用重算也能对上。
KS = (1.0, 0.98, 0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75)


def masks_at(r, width_px, thr, max_width):
    """给定 ridge_scalespace 结果，在阈值 thr 下取 thin/edge 掩膜。
    与 ridge_thin.thin_mask / edge_mask 同式，只把阈值换成参数 —— 避免对
    每个阈值重跑 ridge_scalespace（那是最贵的一步）。"""
    thin = RT.refine_thin((r['ridgeness'] > thr) & (width_px <= max_width))
    strong = np.percentile(r['strength'], 97.0)
    edge = (r['ridgeness'] < -thr) & (r['strength'] >= strong)
    return thin, edge


def attenuate(gray_f, k):
    """按系数 k 衰减对比度，保持局部均值 —— 模拟"峰被压平"而不改结构。

    用大核均值作为局部基线：out = base + k*(gray-base)。
    不能直接 gray*k，那会把整图变暗（等于叠加一个亮度偏移），
    脊的 ridgeness 是中心减两侧的差，整体变暗不影响它，k 就白乘了。
    """
    base = cv2.GaussianBlur(gray_f, (0, 0), 8.0)
    return np.clip(base + k * (gray_f - base), 0, 1)


def eval_one(model, source, images_sub, iteration, resolution,
             max_views=None, tol=2.0, max_width=6.0):
    """一个存盘点上同时产出 A 阈值扫描与 B 受控衰减两组。"""
    from eval_masked import build_scene
    from gaussian_renderer import render
    import torch

    k_sigma, _ = RT.calibrate()
    scene, gaussians, pipe, _ = build_scene(
        model, source, images_sub, iteration, resolution)
    bg = torch.tensor([0., 0., 0.], dtype=torch.float32, device='cuda')
    views = scene.getTestCameras()
    if max_views:
        views = views[:max_views]

    scan, ctrl = {t: [] for t in THRS}, {k: [] for k in KS}
    with torch.no_grad():
        for vi, view in enumerate(views):
            out = render(view, gaussians, pipe, bg,
                         use_trained_exp=False, separate_sh=False)
            pred = out['render'].clamp(0, 1)
            gt = view.original_image[:3].clamp(0, 1).cuda()

            def g8(t):
                a = (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
            gg, rg = g8(gt), g8(pred)
            r_gt = RT.ridge_scalespace(gg)
            r_rd = RT.ridge_scalespace(rg)
            w_gt = r_gt['width_sigma'] * k_sigma
            w_rd = r_rd['width_sigma'] * k_sigma

            # A 阈值扫描：GT 与渲染用同一阈值
            for t in THRS:
                gt_t, gt_e = masks_at(r_gt, w_gt, t, max_width)
                rd_t, rd_e = masks_at(r_rd, w_rd, t, max_width)
                scan[t].append(dict(
                    thin=mask_scores(gt_t, rd_t, tol)['recall'],
                    edge=mask_scores(gt_e, rd_e, tol)['recall'],
                    n_thin=int(gt_t.sum()), n_edge=int(gt_e.sum())))

            # B 受控衰减：拿 GT 自己衰减当"渲染图"，阈值固定在 0.02
            gf = gg.astype(np.float32) / 255.
            gt_t0, gt_e0 = masks_at(r_gt, w_gt, RT.MIN_RIDGENESS, max_width)
            for k in KS:
                att = (gf if k >= 1.0 else attenuate(gf, k))
                # rint 不截断，理由同 thin_perc.ctrl_gap：截断少掉 1 LSB,
                # 把假差距压小 0.006~0.010。2026-10-07 之前回传的 B 表是
                # 截断版，可解释比例偏低这个量，引用时须注明。
                a8 = np.clip(np.rint(att * 255), 0, 255).astype(np.uint8)
                r_a = RT.ridge_scalespace(a8)
                a_t, a_e = masks_at(r_a, r_a['width_sigma'] * k_sigma,
                                    RT.MIN_RIDGENESS, max_width)
                ctrl[k].append(dict(
                    thin=mask_scores(gt_t0, a_t, tol)['recall'],
                    edge=mask_scores(gt_e0, a_e, tol)['recall']))
            print('  视角 %d/%d 完成' % (vi + 1, len(views)), flush=True)
    return scan, ctrl


def report(tag, it, scan, ctrl):
    def m(a):
        a = [x for x in a if x == x]
        return float(np.mean(a)) if a else float('nan')

    print('\n' + '=' * 70)
    print('%s  iter=%d   A1 信度检验' % (tag, it))
    print('=' * 70)
    print('\nA 阈值扫描（MIN_RIDGENESS 默认 0.02）')
    print('%-9s %9s %9s %9s %9s %8s'
          % ('阈值', '细长recall', '边缘recall', '差距', '同向', 'GT脊像素'))
    base = None
    for t in THRS:
        rs = scan[t]
        th, ed = m([r['thin'] for r in rs]), m([r['edge'] for r in rs])
        same = sum(1 for r in rs if r['edge'] > r['thin'])
        npx = m([r['n_thin'] for r in rs])
        if abs(t - RT.MIN_RIDGENESS) < 1e-9:
            base = ed - th
        print('%-9.3f %9.4f %9.4f %+9.4f %4d/%-4d %8.0f'
              % (t, th, ed, ed - th, same, len(rs), npx))
    gaps = [m([r['edge'] for r in scan[t]]) - m([r['thin'] for r in scan[t]])
            for t in THRS]
    print('差距区间 [%.4f, %.4f]，默认阈值处 %.4f，极差/默认值 = %.2f'
          % (min(gaps), max(gaps), base or float('nan'),
             (max(gaps) - min(gaps)) / abs(base) if base else float('nan')))

    print('\nB 受控衰减（GT 自己衰减对比度当渲染图，无任何结构误差）')
    print('%-9s %9s %9s %9s   %s'
          % ('衰减k', '细长recall', '边缘recall', '差距', '说明'))
    for k in KS:
        rs = ctrl[k]
        th, ed = m([r['thin'] for r in rs]), m([r['edge'] for r in rs])
        note = '信度上界，须为 1.0000' if k >= 1.0 else ''
        print('%-9.2f %9.4f %9.4f %+9.4f   %s' % (k, th, ed, ed - th, note))
    print('\n读法：B 组 k 取 E3 实测保留率（细长 0.92~0.97）时的细长 recall，'
          '\n若已接近实测的 0.7747/0.8585，则 recall 的跌幅可由对比度衰减'
          '\n单独解释，与结构重建无关；若仍接近 1.0，则跌幅来自别处'
          '（位置抖动、断开），A1 站得住。')


def main():
    ap = argparse.ArgumentParser(description='thin_recall 的阈值信度检验')
    ap.add_argument('-m', '--model', required=True)
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('-r', '--resolution', type=int, default=1)
    ap.add_argument('--iters', type=int, nargs='*', default=None)
    ap.add_argument('--tol', type=float, default=2.0)
    ap.add_argument('--max_width', type=float, default=6.0)
    ap.add_argument('--max_views', type=int, default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    tag = os.path.basename(os.path.normpath(args.model))
    out = args.out or os.path.join(os.path.dirname(_HERE), 'results',
                                   'thinthr_%s.txt' % tag)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    from selfcap_diag import Tee
    sys.stdout = Tee(out)

    its = args.iters or available_iters(args.model)
    res = {}
    for it in its:
        scan, ctrl = eval_one(args.model, args.source, args.images, it,
                              args.resolution, args.max_views, args.tol,
                              args.max_width)
        report(tag, it, scan, ctrl)
        res[str(it)] = dict(
            scan={str(k): v for k, v in scan.items()},
            ctrl={str(k): v for k, v in ctrl.items()})
    with open(out.replace('.txt', '.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(model=args.model, thrs=list(THRS), ks=list(KS),
                       res=res), f, ensure_ascii=False, indent=1)
    print('\n落盘:', out, '和同名 .json')


if __name__ == '__main__':
    main()
