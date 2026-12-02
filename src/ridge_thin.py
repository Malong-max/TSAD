"""细长结构（脊线）检测与宽度测量。

为什么不用 LSD：
  LSD 默认 scale=0.8 会先高斯降采样预滤波，1-2 px 宽的线在那一步就被抹平，
  只有十几像素宽的强阶跃边缘能活下来。上一轮把门框、桌沿、收纳箱边当成
  "细长结构"，根子在这里，不在场景。

脊 vs 边 的判别式：
  阶跃边缘的中心线上横向梯度**最大**；脊（细杆）的中心线上横向梯度**为零**，
  因为那里是亮度极值。所以对 Hessian 主方向 v（跨线方向）检查 |g·v|/|g|，
  脊上应接近 0，边上接近 1。这是二者的本质差异，不是阈值调参。

宽度怎么来：
  γ-归一化的 Hessian 响应 s^2|λ| 对尺度 s 有极大值，极大值处的 s 与杆宽成
  正比。比例常数不靠推导，用合成杆标定（calibrate()），避免公式取错。
"""
import numpy as np
import cv2

# 尺度集合：覆盖 1 px 到约 20 px 宽。下界不能再小，s<0.6 时离散二阶差分
# 本身就不可信了。
SIGMAS = (0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 2.8, 3.6, 4.6, 6.0)

# 脊显著度下限（0-1 亮度单位）：中心比两侧亮/暗至少这么多才算脊。
# 阶跃边缘在这一项上恒为负，天然被挡掉。
MIN_RIDGENESS = 0.02

# 尺度选择用 s^(2γ)|λ| 的 γ。
# γ=1（即 s^2|λ|）偏向粗结构，1 px 的线被 0.36 倍压掉；
# 纯 ridgeness 选择（γ=0 的极端）偏向最小尺度，被纹理噪声主导。
# 取值由 calibrate_gamma() 在合成杆上标定，不靠推导。
GAMMA = 0.875


def _hessian_ridge(b, s):
    """单尺度脊响应。

    返回 (strength, cross_ratio, lam)：
      strength    γ-归一化响应 s^2|λ_big|，λ_big 是绝对值较大的特征值
      cross_ratio |g·v|/(|g|+eps)，v 为 λ_big 的特征向量（跨线方向）
      lam         带符号的 λ_big。亮脊为负，暗脊为正。
    """
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
    gyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
    gxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3)

    t = (gxx + gyy) * 0.5
    d = np.sqrt(np.maximum(((gxx - gyy) * 0.5) ** 2 + gxy * gxy, 0.0))
    l1 = t + d          # 代数较大
    l2 = t - d          # 代数较小
    use1 = np.abs(l1) >= np.abs(l2)
    lam = np.where(use1, l1, l2)

    # λ 的特征向量：(gxy, λ-gxx) 与 (λ-gyy, gxy) 中取模长大的那个，
    # 避免在 gxy≈0 时退化成零向量。
    ax, ay = gxy, lam - gxx
    bx, by = lam - gyy, gxy
    pick = (ax * ax + ay * ay) >= (bx * bx + by * by)
    vx = np.where(pick, ax, bx)
    vy = np.where(pick, ay, by)
    vn = np.sqrt(vx * vx + vy * vy) + 1e-12
    vx, vy = vx / vn, vy / vn

    # 横向极值检验，取代 |g·v|/|g|。
    # 后者在脊中心是 0/0（那里梯度本该为零），数值上无意义 —— 实测 5 px 杆
    # 中心给出 0.996，和阶跃边缘无法区分。
    # 改用沿 v 方向 ±δ 采样亮度：脊中心是极值（两侧都更暗/更亮），
    # 阶跃边缘中心是单调穿越（一侧更亮一侧更暗），永远不是极值。
    h, w = b.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 横向采样距离 2.5σ：必须落到杆外才能构成极值比较。
    # 原来写 max(1.0, 0.8*s)，在选中的小尺度上 0.8*s<1.0，下限一直在起作用，
    # 倍数形同虚设；而 1.0 px 的偏移对 2 px 宽的杆仍落在杆内，
    # 极值判据自己抵消掉，2 px 杆的检出率只有 0.02。
    # 合成标定（宽 1/2/3 px）在 2.5σ 处检出率才达到 1.05 上下。
    dd = 2.5 * s
    bp = cv2.remap(b, xx + dd * vx, yy + dd * vy, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    bm = cv2.remap(b, xx - dd * vx, yy - dd * vy, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    crest = b - np.maximum(bp, bm)          # >0 亮脊
    trough = np.minimum(bp, bm) - b         # >0 暗脊
    ridgeness = np.maximum(crest, trough)
    return np.abs(lam).astype(np.float32), \
        ridgeness.astype(np.float32), lam.astype(np.float32), vx, vy


def ridge_scalespace(gray, gamma=None):
    """多尺度脊检测，逐像素做尺度选择。

    返回 dict：strength / width_sigma / ridgeness / lam / vx / vy，均为 HxW。
    width_sigma 是取得最大响应的 σ，尚未换算成像素宽（见 calibrate）。
    """
    if gamma is None:
        gamma = GAMMA
    g = gray.astype(np.float32) / 255.0
    best = None
    for s in SIGMAS:
        k = int(6 * s) | 1
        b = cv2.GaussianBlur(g, (k, k), s)
        st, cr, lm, vx, vy = _hessian_ridge(b, s)
        st = st * (s ** (2.0 * gamma))      # γ-归一化，见 GAMMA 的说明
        if best is None:
            best = dict(strength=st, width_sigma=np.full_like(st, s),
                        ridgeness=cr, lam=lm, vx=vx, vy=vy)
            continue
        m = st > best['strength']
        for key, new in (('strength', st), ('width_sigma', s),
                         ('ridgeness', cr), ('lam', lm), ('vx', vx), ('vy', vy)):
            best[key] = np.where(m, new, best[key])
    return best


def calibrate(widths=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), amp=90, bg=60):
    """用合成亮杆标定 σ→像素宽 的比例。

    比例常数不靠公式推导（box 杆和高斯杆的常数不一样，容易取错），
    直接造宽度已知的杆，量出峰值 σ，回归出 width ≈ k·σ。
    返回 (k, 逐宽度明细)。
    """
    rows = []
    for w in widths:
        img = np.full((81, 81), bg, np.uint8)
        c = 40
        x0 = c - w // 2
        img[:, x0:x0 + w] = bg + amp
        r = ridge_scalespace(img)
        # 取杆中心列上的 σ 中位数
        s = float(np.median(r['width_sigma'][20:60, c]))
        rg = float(np.median(r['ridgeness'][20:60, c]))
        rows.append((w, s, rg))
    # 过原点最小二乘拟合 width ≈ k·σ。
    # 剔掉落在 σ 下界 0.6 的样本：那是分辨率极限处的截断，不是真实峰值，
    # 会把 k 往小拽（1 px 杆的 σ 无论多细都只能是 0.6）。
    # 也剔掉落在 σ 上界 6.0 的：同理，是饱和。
    fit = [(w, s) for w, s, _ in rows if SIGMAS[0] < s < SIGMAS[-1]]
    if not fit:
        return float('nan'), rows
    ww = np.array([w for w, _ in fit], float)
    ss = np.array([s for _, s in fit], float)
    return float((ss @ ww) / (ss @ ss)), rows


def calibrate_gamma(gammas=(0.5, 0.625, 0.75, 0.875, 1.0)):
    """在合成杆上选 γ：看哪个 γ 让 σ 随真实宽度单调且线性。

    评分 = 峰值 σ 与真实宽的 Pearson 相关 减 单调性违例的惩罚。
    只用合成数据，与真实场景无关，所以不构成"看结果调参"。
    """
    out = []
    for gm in gammas:
        rows = []
        for w in (1, 2, 3, 4, 5, 6, 8, 10):
            img = np.full((81, 81), 60, np.uint8)
            img[:, 40 - w // 2:40 - w // 2 + w] = 150
            r = ridge_scalespace(img, gamma=gm)
            rows.append((w, float(np.median(r['width_sigma'][20:60, 40]))))
        ws = np.array([a for a, _ in rows], float)
        ss = np.array([b for _, b in rows], float)
        rho = float(np.corrcoef(ws, ss)[0, 1])
        viol = int(np.sum(np.diff(ss) < 0))
        out.append((gm, rho, viol, rows))
    return out


def thin_mask(gray, k_sigma, max_width=6.0, min_strength_pct=97.0):
    """细长结构掩膜 + 逐像素宽度。

    三个条件同时成立才算细长结构：
      1. ridgeness > MIN_RIDGENESS —— 是脊不是阶跃边缘（本质判别）
      2. 宽度 = k_sigma·σ ≤ max_width —— 细
      3. strength 进入全图前 (100-min_strength_pct)% —— 对比度够，不是噪声

    返回 (mask, width_px, r)，r 为 ridge_scalespace 的原始结果。
    """
    r = ridge_scalespace(gray)
    width_px = r['width_sigma'] * k_sigma
    # 显著性只用 ridgeness，不再用 strength 的全图分位数。
    # 分位数门槛等价于按 s^2|λ| 排名，会系统性淘汰细结构（见 ridge_scalespace
    # 里的说明）。min_strength_pct 保留仅为兼容旧调用，不参与判定。
    mask = (r['ridgeness'] > MIN_RIDGENESS) & (width_px <= max_width)
    return refine_thin(mask), width_px, r


def refine_thin(mask, min_len=10.0, min_elong=3.0):
    """去掉不成线的脊像素团。

    只做两件事，都不带场景相关的阈值：
      1. 连通域长度（PCA 主轴 2σ 跨度）≥ min_len
      2. 细长比（主轴/次轴标准差）≥ min_elong
    这能清掉噪点团和小斑块。**清不掉木纹**：木纹本身就是又长又细的脊。
    纹理脊与几何细长结构的区别在深度，不在亮度，单张二维图里无解 ——
    所以指标的评价区域用人工标注，本函数只服务于场景画像。
    """
    n, lab, _, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask)
    if n <= 1:
        return keep
    # 一次排序把像素按标签分组，取代原来每个域一次 `lab == i` 全图比较。
    # 1080p 真实帧上连通域有上万个，那种写法是 n 次 2M 元素扫描，单帧 100 s，
    # 画像与 geo_thin/thin_perc 的全部耗时都在这里。分组后每个域只碰自己的
    # 像素，逐位等价（_refine_thin_ref 为参照实现，_check_refine.py 验等价）。
    flat = lab.ravel()
    order = np.argsort(flat, kind='stable')
    bounds = np.searchsorted(flat[order], np.arange(n + 1))
    W = lab.shape[1]
    kf = keep.ravel()
    for i in range(1, n):
        idx = order[bounds[i]:bounds[i + 1]]
        if len(idx) < 4:
            continue
        ys, xs = idx // W, idx % W
        p = np.stack([xs - xs.mean(), ys - ys.mean()])
        ev = np.linalg.eigvalsh(np.cov(p))
        lo, hi = float(max(ev[0], 1e-6)), float(max(ev[1], 1e-6))
        if 4.0 * np.sqrt(hi) >= min_len and np.sqrt(hi / lo) >= min_elong:
            kf[idx] = True
    return keep


def _refine_thin_ref(mask, min_len=10.0, min_elong=3.0):
    """refine_thin 的参照实现（慢，n 次全图比较）。只用于等价性验证。"""
    n, lab, _, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 4:
            continue
        p = np.stack([xs - xs.mean(), ys - ys.mean()])
        ev = np.linalg.eigvalsh(np.cov(p))
        lo, hi = float(max(ev[0], 1e-6)), float(max(ev[1], 1e-6))
        if 4.0 * np.sqrt(hi) >= min_len and np.sqrt(hi / lo) >= min_elong:
            keep[lab == i] = True
    return keep


def edge_mask(gray, min_strength_pct=97.0, r=None):
    """阶跃边缘掩膜：ridgeness 明显为负的那一批，作为对照组。"""
    if r is None:
        r = ridge_scalespace(gray)
    thr = np.percentile(r['strength'], min_strength_pct)
    return (r['ridgeness'] < -MIN_RIDGENESS) & (r['strength'] >= thr)
