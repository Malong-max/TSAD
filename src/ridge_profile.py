"""沿脊法向取亮度剖面，测峰值对比度与半高宽（docs/thin_absolute.md 的 E3）。

为什么需要它：受控合成证明区域 PSNR 对"细线被擦掉"极敏感（等 PSNR 条件下
差 11.53 dB），而真实基线上细长区与边缘区 PSNR 相当。两者合起来说明基线
没丢掉细长结构的能量，丢的是脊的可检出性 —— 线还在原处，但峰被压平、
宽度被摊开。thin_recall 掉 12.6~18.0 个点量的是这个的后果，不是原因。
E3 直接量原因本身。

两条硬约束：
  1 采样位置与法向**一律取自 GT**。用渲染图自己的法向，等于让已经糊掉的
    结构自己决定在哪测，糊得越厉害测得越"对齐"。
  2 亮脊与暗脊统一成"峰"处理（按 lam 符号翻转），否则暗脊的对比度会出负号
    把中位数拉向 0。
"""
import numpy as np
import cv2

K = 6          # 法向单侧采样半径(px)，覆盖 max_width=6 的脊加两侧背景
STEP = 0.5     # 采样步长(px)，亚像素用双线性插值
MAX_PTS = 3000  # 每视角最多取多少个剖面，超了均匀抽样


def sample_profiles(img, pts, vx, vy):
    """在 pts 处沿 (vx,vy) 取剖面。

    img  HxW float32
    pts  (N,2) 的 (y,x)
    返回 (N, 2K/STEP+1)
    """
    offs = np.arange(-K, K + STEP / 2, STEP, dtype=np.float32)
    y = pts[:, 0].astype(np.float32)[:, None] + offs[None, :] * vy[:, None]
    x = pts[:, 1].astype(np.float32)[:, None] + offs[None, :] * vx[:, None]
    return cv2.remap(img, x, y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def peak_and_fwhm(prof, sign):
    """逐行算峰值对比度与半高宽。prof (N,M)，sign (N,) 为 +1 亮脊 / -1 暗脊。

    基线取两端均值，峰取中心点。半高宽从中心向两侧找首个跌破半高的采样点，
    线性插值定交点；一侧没跌破则记为到边界（下界，会低估膨胀，偏保守）。
    """
    p = prof * sign[:, None]
    M = p.shape[1]
    c = M // 2
    base = 0.5 * (p[:, 0] + p[:, -1])
    amp = p[:, c] - base
    half = base + 0.5 * amp
    xs = []
    for d in (-1, 1):
        rng = range(c, -1, -1) if d < 0 else range(c, M)
        idx = np.full(p.shape[0], c, np.float32)
        hit = np.zeros(p.shape[0], bool)
        prev = np.full(p.shape[0], float(c), np.float32)
        for j in rng:
            below = (p[:, j] < half) & ~hit
            if below.any():
                # 线性插值：在 j 与 prev 之间跌破
                jp = prev[below]
                v1, v2 = p[below, j], np.take_along_axis(
                    p[below], jp.astype(int)[:, None], 1)[:, 0]
                t = np.where(np.abs(v2 - v1) > 1e-12,
                             (v2[:] - half[below]) / (v2 - v1), 0.5)
                idx[below] = jp + (j - jp) * t
                hit[below] = True
            prev[~hit] = j
            if hit.all():
                break
        idx[~hit] = 0 if d < 0 else M - 1
        xs.append(idx)
    fwhm = (xs[1] - xs[0]) * STEP
    return amp, fwhm, base


def measure(gt, rd, mask, r, max_pts=MAX_PTS, seed=0):
    """在 mask 内取点，返回 GT 与渲染的 (amp, fwhm) 及点数。

    gt/rd 为灰度 float32（0-1），mask 为 GT 脊掩膜，r 为 GT 的 ridge_scalespace。
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    if len(ys) > max_pts:
        sel = np.random.default_rng(seed).choice(len(ys), max_pts, False)
        ys, xs = ys[sel], xs[sel]
    pts = np.stack([ys, xs], 1)
    vx = r['vx'][ys, xs].astype(np.float32)
    vy = r['vy'][ys, xs].astype(np.float32)
    # lam < 0 是亮脊（见 ridge_thin._hessian_ridge 的说明）
    sign = np.where(r['lam'][ys, xs] < 0, 1.0, -1.0).astype(np.float32)
    pg = sample_profiles(gt, pts, vx, vy)
    pr = sample_profiles(rd, pts, vx, vy)
    ag, fg, _ = peak_and_fwhm(pg, sign)
    ar, fr, _ = peak_and_fwhm(pr, sign)
    return dict(n=int(len(ys)), amp_gt=ag, amp_rd=ar, fwhm_gt=fg, fwhm_rd=fr)
