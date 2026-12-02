"""细长结构重建质量评价（基于脊掩膜，取代 geo_metrics.py 的线段匹配）。

为什么另开一个文件而不是改 geo_metrics.py：
  geo_metrics.py 用 LSD 线段 + split_thin_vs_edge，实测 LSD 在这个尺度下
  检不出 1-2 px 的细结构，它的"细长组"是门框和桌沿。那套数（thin recall
  0.8793 / 0.8627 / 0.8206）作废。保留原文件便于复核作废结论，新指标走这里。

三项指标，都基于 GT 帧上的脊掩膜（ridge_thin.thin_mask）：
  thin_recall     GT 细长像素中，在渲染图里同样被判为细长脊的比例（容差 tol 膨胀）
  thin_f1         配上 precision，防止方法把满图都做成脊来刷 recall
  thin_psnr       只在 GT 细长像素（膨胀 tol）上算的 PSNR
                  —— 整图 PSNR 看不见细结构丢失，限定区域就看得见

对照组 edge_* 同样三项，在阶跃边缘掩膜上算。方法若只是全局变好，
两组会一起涨；真正改善细长结构，应当细长组涨得明显多（判据 A4）。
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def dilate(mask, tol):
    """按容差膨胀掩膜。tol 是像素半径。

    容差是必要的：渲染图里细结构可能整体偏移一两个像素，那属于位置精度问题，
    不是"丢了"。tol=0 会把亚像素偏移当成完全丢失。
    """
    if tol <= 0:
        return mask
    k = int(2 * tol + 1)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask.astype(np.uint8), el).astype(bool)


def region_psnr(gt, pred, mask):
    """只在 mask 内算 PSNR。gt/pred 为 0-1 float，HxWx3。"""
    if not mask.any():
        return float('nan')
    d = (gt - pred) ** 2
    mse = float(d[mask].mean())
    if mse <= 0:
        return float('inf')
    return float(10.0 * np.log10(1.0 / mse))


def mask_scores(gt_mask, rd_mask, tol):
    """掩膜层面的 recall / precision / f1。"""
    if not gt_mask.any():
        return dict(n=0, recall=float('nan'), precision=float('nan'),
                    f1=float('nan'))
    tp = int((gt_mask & dilate(rd_mask, tol)).sum())
    rec = tp / float(gt_mask.sum())
    # precision 反向算：渲染的脊像素里有多少落在 GT 脊附近
    prec = (float((rd_mask & dilate(gt_mask, tol)).sum())
            / float(rd_mask.sum())) if rd_mask.any() else 0.0
    f1 = (2 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
    return dict(n=int(gt_mask.sum()), recall=float(rec),
                precision=float(prec), f1=float(f1))


def agg(rows, key):
    """按视角聚合。各视角等权，不按像素数加权 —— 否则细结构多的视角会主导。"""
    vs = [r[key] for r in rows if r[key] == r[key]]
    return float(np.mean(vs)) if vs else float('nan')


def summarize(per_view):
    out = {'n_views': len(per_view)}
    for grp in ('thin', 'edge'):
        d = {}
        for k in ('recall', 'precision', 'f1', 'psnr'):
            d[k] = agg([v[grp] for v in per_view], k)
        d['n_px'] = float(np.mean([v[grp]['n'] for v in per_view]))
        out[grp] = d
    out['psnr_full'] = agg(per_view, 'psnr_full')
    return out


def eval_iteration(model, source, images_sub, iteration, resolution,
                   max_views=None, tol=2.0, max_width=6.0):
    """在一个存盘点上评细长结构重建质量。"""
    from eval_masked import build_scene
    from gaussian_renderer import render
    import ridge_thin as RT
    import torch

    k_sigma, _ = RT.calibrate()
    scene, gaussians, pipe, _ = build_scene(
        model, source, images_sub, iteration, resolution)
    bg = torch.tensor([0., 0., 0.], dtype=torch.float32, device='cuda')
    views = scene.getTestCameras()
    if max_views:
        views = views[:max_views]

    per_view = []
    with torch.no_grad():
        for view in views:
            out = render(view, gaussians, pipe, bg,
                         use_trained_exp=False, separate_sh=False)
            pred = out['render'].clamp(0, 1)
            gt = view.original_image[:3].clamp(0, 1).cuda()

            def to_np(t):
                return t.permute(1, 2, 0).cpu().numpy()

            g_np, r_np = to_np(gt), to_np(pred)
            g8 = (g_np * 255).astype(np.uint8)
            r8 = (r_np * 255).astype(np.uint8)
            g_gray = cv2.cvtColor(g8, cv2.COLOR_RGB2GRAY)
            r_gray = cv2.cvtColor(r8, cv2.COLOR_RGB2GRAY)

            # 掩膜一律以 GT 为准来定"哪里是细长结构"；渲染图只用于判断
            # 那些位置是否还是脊。反过来（用渲染图定区域）会让丢结构的方法
            # 因为区域变小而看起来更好。
            g_thin, _, g_r = RT.thin_mask(g_gray, k_sigma, max_width)
            g_edge = RT.edge_mask(g_gray, r=g_r)
            r_thin, _, r_r = RT.thin_mask(r_gray, k_sigma, max_width)
            r_edge = RT.edge_mask(r_gray, r=r_r)

            rec = {'name': view.image_name,
                   'psnr_full': region_psnr(g_np, r_np,
                                            np.ones(g_gray.shape, bool))}
            for grp, gm, rm in (('thin', g_thin, r_thin),
                                ('edge', g_edge, r_edge)):
                s = mask_scores(gm, rm, tol)
                s['psnr'] = region_psnr(g_np, r_np, dilate(gm, tol))
                rec[grp] = s
            per_view.append(rec)

    res = summarize(per_view)
    res.update(iteration=iteration, resolution=resolution, tol=tol,
               max_width=max_width, k_sigma=k_sigma, per_view=per_view)
    return res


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
    ap = argparse.ArgumentParser(description='细长结构重建质量（脊掩膜版）')
    ap.add_argument('-m', '--model', required=True)
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('-r', '--resolution', type=int, default=-1,
                    help='必须与训练时的 -r 一致')
    ap.add_argument('--iters', type=int, nargs='*', default=None)
    ap.add_argument('--tol', type=float, default=2.0,
                    help='掩膜匹配容差（像素半径）')
    ap.add_argument('--max_width', type=float, default=6.0)
    ap.add_argument('--max_views', type=int, default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    have = available_iters(args.model)
    if not have:
        print('没有存盘点:', args.model)
        return 1
    iters = [i for i in (args.iters or have) if i in have]
    if not iters:
        print('要的迭代都没有。可用:', have)
        return 1

    out = args.out or os.path.join(
        _HERE, '..', 'results',
        'geothin_%s.json' % os.path.basename(args.model.rstrip('\\/')))
    rows = []
    for it in iters:
        print('== iteration %d ==' % it, flush=True)
        r = eval_iteration(args.model, args.source, args.images, it,
                           args.resolution, args.max_views, args.tol,
                           args.max_width)
        rows.append(r)
        t, e = r['thin'], r['edge']
        print('  细长 n=%.0fpx recall=%.4f prec=%.4f f1=%.4f psnr=%.3f'
              % (t['n_px'], t['recall'], t['precision'], t['f1'], t['psnr']))
        print('  边缘 n=%.0fpx recall=%.4f prec=%.4f f1=%.4f psnr=%.3f'
              % (e['n_px'], e['recall'], e['precision'], e['f1'], e['psnr']))
        print('  整图 psnr=%.3f   细长区比整图低 %.3f dB'
              % (r['psnr_full'], r['psnr_full'] - t['psnr']), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'model': args.model, 'source': args.source,
                   'iters': rows}, f, ensure_ascii=False, indent=2)
    print('\n结果 ->', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
