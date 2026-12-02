"""评测协议缺陷的量化：残余位姿误差在测试视角上表现为整图位移，PSNR 把它计成了重建误差。

## 为什么要有这个脚本（2026-09-25 发现）

用户观察到两件事，指向同一个问题：
  1. 图 6 四联定性图肉眼看不出差别（而 base 与对照组在该视角差 6.93 dB）
  2. 三个方法与对照组的 PSNR 差都在 0.2 dB 以内

实测：对照组渲染图相对 GT 存在系统性整图位移，26/32 视角非零，只做 2D 整体平移
就能回收 **+0.643 dB**（最大 +2.94 dB）。我们三个方法争夺的全部空间只有 0.15 dB，
比这个未被消除的伪影小 4 倍。所以之前的比较是在噪声里比。

位移方向逐视角不一致（dx 均值 0.09 / 标准差 1.01），所以不是单个全局刚体变换，
而是**逐相机残余位姿误差**投影到像面。这与 results/pose_residual_truck.json 记录的
残余 0.1164 度一致：0.1164 度 × 焦距约 1160 px ≈ 2.4 px，量级对得上。

## 文献依据：BARF 的做法（我们漏了两步）

BARF (arXiv 2104.06405) 官方实现 model/barf.py：
  - `prealign_cameras`（L107）：评测前用 Procrustes 分析求 sim3，把学到的位姿对齐
    到 GT 坐标系，再算位姿误差。我们的 pose_residual.py 没做这步。
  - `evaluate_test_time_photometric_optim`（L154）：**测试视角单独再优化一个 se3
    参数**，注释原文 "use another se3 Parameter to absorb the remaining pose
    errors"。即 BARF 承认残余位姿误差会污染测试渲染，用测试时位姿精调来消除它。

也就是说：带噪位姿类工作的标准评测协议本就包含测试时位姿对齐，我们一直缺这一步。
之前报告第五节把它写成"审稿人会问、需要交代"的写作细节，严重低估了量级。

## 本脚本做什么

对每个测试视角，在渲染图与 GT 之间估计并补偿 2D 位移，报告补偿前后的指标。
这是 BARF 测试时 se3 优化的**廉价 2D 代理**：不需要重新渲染，就能估出
"扣掉错位后还剩多少真实重建差距"。用于判断：
  - 补偿后三个方法的差距是否仍在同一量级（若是，则方法间差异确实是噪声）
  - base 与对照组的 3.7 dB 缺口里，有多少只是错位

## 估计方法：为什么最终用暴力搜索，不用相位相关（2026-09-25 实测踩坑）

先写的相位相关（一次 FFT、亚像素精度）**不可靠，已弃用**。实测在 po_on_r0.5b 上
均值只回收 +0.062 dB，而整像素暴力搜索回收 +0.643 dB，差 10 倍。查清了原因：
  - 不是重采样或符号错误：对视角 00020 用暴力最优 (-1,-3) 时，shift_img 与
    np.roll 给出同一个 22.778 dB，两条路径一致。
  - 是相位相关本身估偏：该视角它估 dx=-3.87（真实最优 -3），补偿后 22.24 < 22.78。
  - 更致命的是 **14/32 视角负回收**，最差 -2.46 dB。渲染图与 GT 之间除了位移还有
    真实的重建差异（模糊、细节缺失），违反了相位相关的纯平移假设，峰值被带跑。

所以本脚本用暴力整像素搜索：按定义每个视角取最优位移，给出的是可回收量的**下界**，
不会因估计器失效而低估。慢（32 张图数分钟）但可信。亚像素那点精度在这里不值得。
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def load(model, kind, view, root='output', method='ours_30000'):
    p = os.path.join(root, model, 'test', method, kind, view)
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float64) / 255.0


def psnr(a, b):
    return 10 * np.log10(1.0 / ((a - b) ** 2).mean())


def phase_shift(ref, img):
    """相位相关估计 img 相对 ref 的整体位移，返回 (dy, dx) 亚像素。

    用灰度 + Hann 窗（边界不连续会在频域产生十字伪影，污染峰值定位）。
    """
    g1 = ref.mean(axis=2)
    g2 = img.mean(axis=2)
    H, W = g1.shape
    wy = np.hanning(H)[:, None]
    wx = np.hanning(W)[None, :]
    w = wy * wx
    F1 = np.fft.fft2((g1 - g1.mean()) * w)
    F2 = np.fft.fft2((g2 - g2.mean()) * w)
    R = F1 * np.conj(F2)
    R /= np.maximum(np.abs(R), 1e-12)          # 只保留相位
    c = np.real(np.fft.ifft2(R))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)

    def par(m, i, n):
        """抛物线拟合取亚像素峰位"""
        a = m[(i - 1) % n], m[i], m[(i + 1) % n]
        d = a[0] - 2 * a[1] + a[2]
        return i + (0.0 if abs(d) < 1e-12 else 0.5 * (a[0] - a[2]) / d)

    fy = par(c[:, ix], iy, H)
    fx = par(c[iy, :], ix, W)
    if fy > H / 2:
        fy -= H
    if fx > W / 2:
        fx -= W
    return fy, fx


def shift_img(img, dy, dx):
    """按亚像素位移重采样（双线性）。用 map_coordinates 保证与 GT 网格对齐。"""
    from scipy.ndimage import map_coordinates
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    sy, sx = yy - dy, xx - dx
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = map_coordinates(img[..., c], [sy, sx], order=1,
                                      mode='nearest')
    return out


def best_shift(gt, r, rng=6, crop=40):
    """暴力搜索整像素最优位移，返回 (最优PSNR, dy, dx)。

    用积分图无法加速（目标是 PSNR 不是窗口和），但 13x13 次 roll 可接受。
    crop 在比较时统一裁边，避免 roll 的循环边界污染。
    """
    c = crop
    best = (-1e9, 0, 0)
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            a = np.roll(np.roll(r, dy, 0), dx, 1)
            p = psnr(a[c:-c, c:-c], gt[c:-c, c:-c])
            if p > best[0]:
                best = (p, dy, dx)
    return best


def eval_model(model, views, crop=40, gt_model='pose_s0_r0', rng=6):
    """返回逐视角 (原始 PSNR, 补偿后 PSNR, dy, dx)。

    crop：补偿会引入边界无效区域，统一裁掉边框再算指标，原始值也用同样裁剪，
    保证两者可比（这是必须的，否则"补偿后变好"可能只是裁掉了难的边缘）。
    """
    rec = []
    c = crop
    for v in views:
        gt = load(gt_model, 'gt', v)
        r = load(model, 'renders', v)
        p0 = psnr(r[c:-c, c:-c], gt[c:-c, c:-c])
        p1, dy, dx = best_shift(gt, r, rng, crop)
        rec.append(dict(view=v, psnr=p0, psnr_aligned=p1, dy=dy, dx=dx,
                        gain=p1 - p0))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', '--models', nargs='+',
                    default=['pose_s0_r0', 'po_on_r0.5b', 'ad_g05'])
    ap.add_argument('--crop', type=int, default=40)
    ap.add_argument('--out', default='results/eval_protocol.json')
    cfg = ap.parse_args()

    views = sorted(os.listdir(os.path.join(
        'output', cfg.models[-1], 'test', 'ours_30000', 'renders')))
    allr = {}
    print('{:<14}{:>9}{:>10}{:>9}{:>21}'.format(
        '模型', '原PSNR', '对齐后', '回收dB', '位移(px, 均值±标准差)'))
    for m in cfg.models:
        rec = eval_model(m, views, cfg.crop)
        p0 = np.mean([r['psnr'] for r in rec])
        p1 = np.mean([r['psnr_aligned'] for r in rec])
        dy = np.array([r['dy'] for r in rec])
        dx = np.array([r['dx'] for r in rec])
        mag = np.hypot(dy, dx)
        allr[m] = dict(psnr=p0, psnr_aligned=p1, gain=p1 - p0,
                       shift_mag_mean=float(mag.mean()),
                       shift_mag_max=float(mag.max()),
                       dy_mean=float(dy.mean()), dy_std=float(dy.std()),
                       dx_mean=float(dx.mean()), dx_std=float(dx.std()),
                       per_view=rec)
        print('{:<14}{:>9.3f}{:>10.3f}{:>9.3f}   |d|={:.2f}±{:.2f} max {:.2f}'
              .format(m, p0, p1, p1 - p0, mag.mean(), mag.std(), mag.max()))

    print()
    if 'po_on_r0.5b' in allr and 'ad_g05' in allr:
        a, b = allr['ad_g05'], allr['po_on_r0.5b']
        print('ad_g05 − 对照组：对齐前 {:+.4f} dB，对齐后 {:+.4f} dB'.format(
            a['psnr'] - b['psnr'], a['psnr_aligned'] - b['psnr_aligned']))
    if 'pose_s0_r0' in allr and 'po_on_r0.5b' in allr:
        g = allr['pose_s0_r0'], allr['po_on_r0.5b']
        print('base − 对照组缺口：对齐前 {:.3f} dB，对齐后 {:.3f} dB '
              '（错位贡献了 {:.3f} dB，占 {:.1f}%）'.format(
                  g[0]['psnr'] - g[1]['psnr'],
                  g[0]['psnr_aligned'] - g[1]['psnr_aligned'],
                  (g[0]['psnr'] - g[1]['psnr'])
                  - (g[0]['psnr_aligned'] - g[1]['psnr_aligned']),
                  100 * ((g[0]['psnr'] - g[1]['psnr'])
                         - (g[0]['psnr_aligned'] - g[1]['psnr_aligned']))
                  / (g[0]['psnr'] - g[1]['psnr'])))
    with open(cfg.out, 'w', encoding='utf-8') as f:
        json.dump(allr, f, indent=1, ensure_ascii=False)
    print('已写出', cfg.out)


if __name__ == '__main__':
    main()
