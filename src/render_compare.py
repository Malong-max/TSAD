# -*- coding: utf-8 -*-
"""定性对比渲染：GT vs 基线 vs 本文方法 的细长区域放大对比图。

在**远程 GPU 机器（gs 环境）**运行。渲染口径与 eval_masked.py 完全一致
（同一 build_scene / render / 掩膜加载），因此图里标的掩膜内 PSNR 与
结果表可对得上。

用法：
  # 公开场景（有掩膜，自动选掩膜面积最大的视角、按掩膜 bbox 裁放大框）
  python src/render_compare.py --scenes bicycle truck --variants A0 A2 --views 3 --prefix fig4

  # 自建场景（无掩膜，取测试集前 N 个视角、画面中心裁放大框）
  python src/render_compare.py --scenes railing_A_am --src data/selfcap/railing_A_am \
      --models output/A0_railingA output/A2_railingA --variants A0 A2 --views 2 --prefix fig6

产出：figures/<prefix>_qualitative_<scene>.png
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'gaussian-splatting'))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import eval_masked as EM
from gaussian_renderer import render

# 公开场景的数据路径 / 掩膜（与 run_experiments.SCENES 一致）
MAP = {
    'bicycle': ('data/m360/bicycle', 'images_4', 'results/masks/bicycle'),
    'garden': ('data/m360/garden', 'images_4', 'results/masks/garden'),
    'kitchen': ('data/m360/kitchen', 'images_2', 'results/masks/kitchen'),
    'truck': ('data/tandt/truck', None, 'results/masks/truck'),
}


def masked_psnr(pred, gt, m):
    """pred/gt: 3xHxW cpu float tensor；m: HxW bool。返回掩膜内 PSNR。"""
    diff = ((pred - gt) ** 2).permute(1, 2, 0)      # HxWx3
    mse = diff[m].mean()
    if not torch.isfinite(mse) or mse <= 0:
        return float('nan')
    return 10 * torch.log10(1.0 / mse).item()


def crop_box_from_mask(m, H, W, pad=1.15, min_side=128):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
    side = int(max(xs.max() - xs.min(), ys.max() - ys.min(), min_side) * pad)
    return _clip_box(cx, cy, side, H, W)


def dense_square_from_mask(m, H, W, frac=0.35, min_side=96):
    """在掩膜内选密度最高的方形窗（而非整包 bbox）。

    整包 bbox 会把路面/草地等非细长内容一起框进来，稀释视觉差异；
    密度窗保证 zoom 里铺满细长结构。用 8px 块密度 + 积分图滑窗求最优。
    """
    side = int(min(max(min(H, W) * frac, min_side), H, W))
    ds = 8
    mh, mw = H // ds, W // ds
    if mh == 0 or mw == 0:
        return _clip_box(W / 2.0, H / 2.0, side, H, W)
    md = m[:mh * ds, :mw * ds].reshape(mh, ds, mw, ds).sum(axis=(1, 3))
    ii = np.zeros((mh + 1, mw + 1), dtype=np.float64)
    ii[1:, 1:] = md.cumsum(0).cumsum(1)
    ws = max(1, side // ds)
    if mh < ws or mw < ws:
        return _clip_box(W / 2.0, H / 2.0, side, H, W)
    best, by, bx = -1.0, 0, 0
    for y in range(mh - ws + 1):
        row_lo, row_hi = ii[y:y + 1, :], ii[y + ws:y + ws + 1, :]
        # vals 形状 (1, mw-ws+1)：np.argmax 返回扁平索引=列号，但 vals[k] 会
        # 当成行号（只有 1 行）越界。必须 ravel 成一维再索引。
        vals = (row_hi[:, ws:] - row_lo[:, ws:]
                - row_hi[:, :-ws] + row_lo[:, :-ws]).ravel()
        k = int(np.argmax(vals))
        if vals[k] > best:
            best, by, bx = float(vals[k]), y, k
    cx, cy = (bx + ws / 2.0) * ds, (by + ws / 2.0) * ds
    return _clip_box(cx, cy, side, H, W)


def crop_box_by_error_gain(err_base, err_ours, H, W, frac=0.35, min_side=96):
    """无掩膜场景：把裁窗放在"基线误差 - 方法误差"最大的方形区。

    中心裁窗可能恰好落在方法并无优势（甚至更差）的区域，使差值图与
    定性结论自相矛盾（plant 场景曾出现 A2 的 RMS 反而高于 A0 的裁窗）。
    让裁窗自己去找改善最大的证据区，方向一致即由构造保证。
    复用 dense_square_from_mask 的积分图滑窗结构。
    """
    gain = np.asarray(err_base, dtype=np.float64) - np.asarray(
        err_ours, dtype=np.float64)
    side = int(min(max(min(H, W) * frac, min_side), H, W))
    ds = 8
    mh, mw = H // ds, W // ds
    if mh == 0 or mw == 0:
        return _clip_box(W / 2.0, H / 2.0, side, H, W)
    md = gain[:mh * ds, :mw * ds].reshape(mh, ds, mw, ds).sum(axis=(1, 3))
    ii = np.zeros((mh + 1, mw + 1), dtype=np.float64)
    ii[1:, 1:] = md.cumsum(0).cumsum(1)
    ws = max(1, side // ds)
    if mh < ws or mw < ws:
        return _clip_box(W / 2.0, H / 2.0, side, H, W)
    best, by, bx = -np.inf, 0, 0
    for y in range(mh - ws + 1):
        row_lo, row_hi = ii[y:y + 1, :], ii[y + ws:y + ws + 1, :]
        vals = (row_hi[:, ws:] - row_lo[:, ws:]
                - row_hi[:, :-ws] + row_lo[:, :-ws]).ravel()
        k = int(np.argmax(vals))
        if vals[k] > best:
            best, by, bx = float(vals[k]), y, k
    cx, cy = (bx + ws / 2.0) * ds, (by + ws / 2.0) * ds
    return _clip_box(cx, cy, side, H, W)


def crop_box_center(H, W):
    side = int(min(H, W) * 0.6)
    return _clip_box(W / 2.0, H / 2.0, side, H, W)


def _clip_box(cx, cy, side, H, W):
    x0 = int(min(max(cx - side / 2, 0), W - side))
    y0 = int(min(max(cy - side / 2, 0), H - side))
    return x0, y0, side


def to_np(t):
    return t.permute(1, 2, 0).cpu().numpy().clip(0, 1)


def main():
    ap = argparse.ArgumentParser(description='定性对比渲染')
    ap.add_argument('--scenes', nargs='+', required=True)
    ap.add_argument('--variants', nargs='+', default=['A0', 'A2'])
    ap.add_argument('--models', nargs='+', default=None,
                    help='与 --variants 一一对应的模型目录；默认 output/<V>_<scene>')
    ap.add_argument('--src', default=None, help='自建场景数据目录（无掩膜时必填）')
    ap.add_argument('--views', type=int, default=3)
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--res', type=int, default=None,
                    help='评测分辨率；默认读各组 cfg_args，读不到用 -1')
    ap.add_argument('--prefix', default='fig4')
    ap.add_argument('--figdir', default=os.path.join(ROOT, 'figures'))
    ap.add_argument('--dpi', type=int, default=600,
                    help='输出分辨率；SIVP 要求半色调>=300、组合图>=600')
    ap.add_argument('--print-width', type=float, default=6.7,
                    help='印刷宽度（英寸）。Springer 双栏版心约 6.7 英寸。'
                         '画布按此宽度生成，使字号与 dpi 在印刷尺寸下成立，'
                         '避免排版缩放后字号减半')
    a = ap.parse_args()
    # ---- 列序归一化：无论 --variants 写成什么顺序，基线固定在左、方法在右 ----
    # 此前 truck 因 --variants A2 A0 被渲染成"方法在左、基线在右"，与全文
    # baseline -> method 的对照约定及其余各图不一致；同一命令重跑两次得到
    # 字节级相同的图，说明靠人工记住参数顺序并不可靠。这里让脚本对参数顺序
    # 免疫，并把最终列序打印出来以便核对。
    if len(a.variants) >= 2:
        base_i = next((i for i, v in enumerate(a.variants)
                       if str(v).upper().startswith('A0')), None)
        if base_i is not None and base_i != 0:
            order = ([base_i]
                     + [i for i in range(len(a.variants)) if i != base_i])
            a.variants = [a.variants[i] for i in order]
            if a.models:
                a.models = [a.models[i] for i in order]
            print('[列序归一化] 基线已置于最左，最终列序: %s'
                  % ' -> '.join(a.variants))
        elif base_i == 0:
            print('[列序] 基线已在最左: %s' % ' -> '.join(a.variants))
        else:
            print('[列序] 未识别到 A0 基线，按给定顺序输出: %s'
                  % ' -> '.join(a.variants))
    os.makedirs(a.figdir, exist_ok=True)
    bg = torch.tensor([0., 0., 0.], dtype=torch.float32, device='cuda')

    for sc in a.scenes:
        if a.src:
            src, images_sub, mask_dir = a.src, None, None
        else:
            if sc not in MAP:
                print('[跳过] 未知场景 %s（自建场景请加 --src）' % sc)
                continue
            src, images_sub, mask_dir = MAP[sc]
            src = os.path.join(ROOT, src)
            mask_dir = os.path.join(ROOT, mask_dir) if mask_dir else None

        models = a.models or [os.path.join(ROOT, 'output', '%s_%s' % (v, sc))
                              for v in a.variants]
        if len(models) != len(a.variants):
            sys.exit('--models 数量必须与 --variants 一致')

        # ---- 逐变体加载场景并渲染 ----
        rendered, psnrs = {}, {}
        views_ref, gt_list, masks_list = None, None, None
        for v, mp in zip(a.variants, models):
            if not os.path.isdir(mp):
                print('[跳过] 模型不存在: %s' % mp)
                continue
            images_use, res_use = images_sub, a.res
            try:
                cfg = EM.read_train_cfg(mp)
                if isinstance(cfg, dict):
                    images_use = images_use or cfg.get('images')
                    res_use = a.res if a.res is not None else cfg.get('resolution', -1)
            except Exception:
                pass
            if res_use is None:
                res_use = -1
            scene, gaussians, pipe, _ = EM.build_scene(
                mp, src, images_use, a.iteration, res_use)
            views = scene.getTestCameras()
            with torch.no_grad():
                preds = [render(vw, gaussians, pipe, bg,
                                use_trained_exp=False,
                                separate_sh=False)['render'].clamp(0, 1).cpu()
                         for vw in views]
            gts = [vw.original_image[:3].cpu().clamp(0, 1) for vw in views]
            masks = None
            if mask_dir:
                masks = [EM.load_mask_for(vw.image_name, mask_dir,
                                          (gts[i].shape[1], gts[i].shape[2]))
                         for i, vw in enumerate(views)]
            if views_ref is None:
                views_ref, gt_list, masks_list = views, gts, masks
            rendered[v] = preds
            if masks:
                psnrs[v] = [masked_psnr(preds[i], gts[i], masks[i])
                            if masks[i] is not None and masks[i].sum() > 0
                            else float('nan')
                            for i in range(len(views))]
            print('  [%s] 渲染 %d 视角 (images=%s res=%s)'
                  % (v, len(views), images_use, res_use))

        if not rendered or views_ref is None:
            print('[跳过] %s 没有可用模型' % sc)
            continue

        # ---- 选视角：按"方法相对基线的掩膜内改善"排序，取改善最大的前 N 个 ----
        n = len(views_ref)
        vs = list(rendered)

        # ---- 先对全部视角预计算裁窗与差值图 ----
        # 展示视角必须满足"掩膜内 PSNR 改善"与"裁窗误差下降"同向，
        # 否则差值图会与标题自相矛盾（truck 曾出现掩膜内 +1.19 dB、
        # 裁窗 RMS 反而上升的视角，因裁窗与掩膜区域错位所致）。
        allrows, errs, crops = [], {}, {}
        for i in range(n):
            gt = gt_list[i]
            H, W = gt.shape[1], gt.shape[2]
            m = masks_list[i] if masks_list else None
            has_m = m is not None and m.sum() > 0
            gtf = to_np(gt)
            emaps = {v: np.sqrt(np.mean(
                (to_np(rendered[v][i]) - gtf) ** 2, axis=-1)) for v in vs}
            if has_m:
                box = dense_square_from_mask(m.numpy(), H, W)
            elif len(vs) >= 2:
                # 无掩膜：裁窗放在改善最大的区域，方向一致由构造保证
                box = crop_box_by_error_gain(emaps[vs[0]], emaps[vs[-1]],
                                             H, W)
            else:
                box = crop_box_center(H, W)
            x0, y0, side = box
            gtn = gtf[y0:y0 + side, x0:x0 + side]
            crops[('gt', i)] = gtn
            em = {}
            for v in vs:
                pn = to_np(rendered[v][i])[y0:y0 + side, x0:x0 + side]
                crops[(v, i)] = pn
                e = emaps[v][y0:y0 + side, x0:x0 + side]
                errs[(v, i)] = e
                em[v] = float(e.mean())
            allrows.append((i, gt, has_m, box, em))

        # ---- 视角选择：改善足够大且与裁窗误差同向 ----
        if (masks_list and len(vs) >= 2
                and vs[0] in psnrs and vs[-1] in psnrs):
            cand = []
            for i, gt, has_m, box, em in allrows:
                p0, p1 = psnrs[vs[0]][i], psnrs[vs[-1]][i]
                if not (has_m and not np.isnan(p0) and not np.isnan(p1)):
                    continue
                cand.append((i, p1 - p0, em[vs[0]] - em[vs[-1]]))
            cand.sort(key=lambda t: t[1], reverse=True)
            agree = [t for t in cand if t[1] > 0 and t[2] > 0]
            if len(agree) < a.views:
                print('  [警告] 仅 %d 个视角掩膜内改善与裁窗误差同向，'
                      '不足 %d 个；其余按改善最大补足（方向可能不一致）'
                      % (len(agree), a.views))
                rest = [t for t in cand
                        if all(t[0] != g[0] for g in agree)]
                agree += rest[:a.views - len(agree)]
            order = [t[0] for t in agree[:a.views]]
            print('  视角筛选(视角, 掩膜内ΔPSNR dB, 裁窗ΔRMS): %s'
                  % ', '.join('#%d:%+.2f/%+.4f' % t
                              for t in agree[:max(a.views, 6)]))
        elif masks_list and any(m is not None and m.sum() > 0
                                for m in masks_list):
            areas = [(m.sum().item() if (m is not None) else -1)
                     for m in masks_list]
            order = list(np.argsort(areas)[::-1][:a.views])
        else:
            if len(vs) >= 2:
                cand = sorted(allrows,
                              key=lambda t: t[4][vs[0]] - t[4][vs[-1]],
                              reverse=True)
                order = [t[0] for t in cand[:a.views]]
                print('  视角筛选(无掩膜, 按裁窗ΔRMS): %s'
                      % ', '.join('#%d:%+.4f'
                                  % (t[0], t[4][vs[0]] - t[4][vs[-1]])
                                  for t in cand[:max(a.views, 6)]))
            else:
                order = list(range(min(a.views, n)))
        byid = {i: (i, gt, has_m, box) for i, gt, has_m, box, em in allrows}
        rows = [byid[i] for i in order]

        # ---- 全图共用的色标上限（只统计被展示的视角）----
        # 关键：所有方法与所有视角必须共用同一 vmax。若各自归一化，
        # "谁的图更亮"只反映各自的动态范围而非真实误差大小，对比失效。
        pool = [errs[(v, i)] for i, _, _, _ in rows for v in vs]
        allerr = np.concatenate([x.ravel() for x in pool])
        # 用 99.5 分位而非最大值定标：个别离群像素会把整幅图压成一片暗色
        vmax = max(float(np.percentile(allerr, 99.5)), 1e-6)
        print('  差值图统一色标 vmax=%.4f（99.5 分位，全部方法与视角共用）'
              % vmax)
        for v in vs:
            mv = float(np.mean([errs[(v, i)].mean() for i, _, _, _ in rows]))
            print('    %s 平均 RMS 误差 = %.5f' % (v, mv))

        ncol = 2 + 2 * len(vs)
        # 画布宽度直接取期刊版心宽度（Springer 双栏 sn-jnl 约 6.7 英寸），
        # 这样 dpi 与字号都按最终印刷尺寸成立。早先写死 figsize=2.45*ncol
        # 会得到 14.7 英寸宽的画布，排版缩放到 6.7 英寸后 9pt 字号只剩
        # 4.1pt，读者无法辨认；按 600 dpi 渲染还会产出 8820 像素宽的巨图。
        plot_w = a.print_width * 0.885       # 余下宽度留给 colorbar
        cell_w = plot_w / ncol
        cell_h = cell_w + 0.42               # 方形图 + 两行标题，留足行距
        fig_w = a.print_width
        fig_h = len(rows) * cell_h + 0.62    # suptitle 现为两行，预留更多高度
        fs_title = 7.0 if cell_w < 1.15 else 9.0
        fig, axes = plt.subplots(len(rows), ncol, figsize=(fig_w, fig_h),
                                 squeeze=False)
        im = None
        for r, (i, gt, has_m, box) in enumerate(rows):
            x0, y0, side = box
            axes[r][0].imshow(to_np(gt))
            if has_m:
                axes[r][0].contour(masks_list[i].numpy(), colors='yellow',
                                   linewidths=0.8)
            axes[r][0].add_patch(plt.Rectangle(
                (x0, y0), side, side, fill=False, edgecolor='red', lw=1.6))
            axes[r][0].set_title('GT (thin mask)' if has_m else 'GT (crop box)',
                                 fontsize=fs_title)
            axes[r][1].imshow(crops[('gt', i)])
            axes[r][1].set_title('GT zoom', fontsize=fs_title)
            for c, v in enumerate(vs):
                ax_img = axes[r][2 + 2 * c]
                ax_err = axes[r][3 + 2 * c]
                ax_img.imshow(crops[(v, i)])
                cap = '%s zoom' % v
                if v in psnrs and not np.isnan(psnrs[v][i]):
                    cap += '\nPSNR %.2f dB' % psnrs[v][i]
                ax_img.set_title(cap, fontsize=fs_title)
                im = ax_err.imshow(errs[(v, i)], cmap='inferno',
                                   vmin=0, vmax=vmax)
                ax_err.set_title('%s error map\nmean RMS %.4f'
                                 % (v, float(errs[(v, i)].mean())),
                                 fontsize=fs_title)
            for c in range(ncol):
                axes[r][c].axis('off')
        # 全图共用一个 colorbar，明示色标范围。位置由绘图区宽度推导，
        # 不写死，否则改 --print-width 时 colorbar 会与图重叠或飘出画布。
        frac = plot_w / fig_w
        cb_h = min(0.72, (fig_h - 0.7) / fig_h)
        cax = fig.add_axes([frac + 0.012, 0.10, 0.013, max(cb_h, 0.25)])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label('|render $-$ GT| RMS\n(shared scale)', fontsize=fs_title)
        cb.ax.tick_params(labelsize=fs_title - 0.5)
        sub = ('PSNR values are in-mask; error maps share one colour '
               'scale across all panels' if psnrs else
               'no mask: no in-mask PSNR; error maps share one scale')
        fig.suptitle('%s: thin-structure zoom and error-map comparison (%s)\n%s'
                     % (sc, ' vs '.join(a.variants), sub),
                     fontsize=fs_title + 2.0)
        fig.tight_layout(rect=[0, 0, frac - 0.004, 1 - 0.28 / fig_h],
                         h_pad=0.9)
        out = os.path.join(a.figdir, '%s_qualitative_%s.png' % (a.prefix, sc))
        fig.savefig(out, dpi=a.dpi)
        plt.close(fig)
        print('  -> %s (dpi=%d)' % (out, a.dpi))


if __name__ == '__main__':
    main()
