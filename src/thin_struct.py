# -*- coding: utf-8 -*-
"""细长结构检测与掩膜生成（方向一的基础模块）

目标：在图像上定位栏杆、轮辐、电线、椅背这类细长结构，产出二值掩膜。
掩膜有两个用途：
  1. 评测用 —— 在掩膜内单独算 PSNR/LPIPS，量化 3DGS 在细长结构上的短板
  2. 训练用 —— 后续把掩膜投影到 3D，指导结构感知致密化

检测融合三路证据，都不需要训练和标注：
  a. LSD 线段检测：直接找直线状结构（栏杆、扶手、电线）
  b. 形态学骨架宽度：细长 = 局部前景宽度小，用距离变换判定
  c. 边缘密度：细长结构区域单位面积边缘多（轮辐、格栅）
"""
import os
import numpy as np
import cv2


def detect_lines(gray, min_len_ratio=0.04, thickness=3):
    """LSD 线段检测 -> 线段掩膜

    Args:
        min_len_ratio: 最短线段长度占图像对角线的比例，滤掉碎线
        thickness: 线段绘制宽度（像素），略粗以覆盖结构本体
    Returns:
        mask (uint8 0/255), lines (N,4)
    """
    h, w = gray.shape
    diag = np.hypot(h, w)
    lsd = cv2.createLineSegmentDetector()
    res = lsd.detect(gray)
    seg = res[0]
    mask = np.zeros((h, w), np.uint8)
    keep = []
    if seg is None:
        return mask, np.zeros((0, 4), np.float32)
    seg = seg.reshape(-1, 4)
    min_len = min_len_ratio * diag
    for x1, y1, x2, y2 in seg:
        if np.hypot(x2 - x1, y2 - y1) < min_len:
            continue
        keep.append([x1, y1, x2, y2])
        cv2.line(mask, (int(round(x1)), int(round(y1))),
                 (int(round(x2)), int(round(y2))), 255, thickness)
    return mask, np.array(keep, np.float32)


def detect_thin_by_width(gray, max_width=6, canny_lo=60, canny_hi=160):
    """按局部宽度判定细长结构

    原理：对边缘图做闭运算得到结构前景，再做距离变换。
    距离变换值 = 该点到最近背景的距离 ≈ 局部半宽。
    半宽小于阈值的前景点即为细长结构。
    """
    edges = cv2.Canny(gray, canny_lo, canny_hi)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=2)
    dist = cv2.distanceTransform((fg > 0).astype(np.uint8),
                                 cv2.DIST_L2, 3)
    thin = ((dist > 0) & (dist <= max_width / 2.0)).astype(np.uint8) * 255
    return thin


def detect_edge_density(gray, win=15, pct=88):
    """边缘密度掩膜：捕捉轮辐、格栅这类密集细结构

    单纯的线段检测会漏掉弯曲或过短的结构，
    但这类区域的共同特征是边缘密度显著高于周围。
    """
    edges = (cv2.Canny(gray, 60, 160) > 0).astype(np.float32)
    dens = cv2.boxFilter(edges, -1, (win, win), normalize=True)
    thr = np.percentile(dens[dens > 0], pct) if (dens > 0).any() else 1.0
    return ((dens >= thr) & (dens > 0)).astype(np.uint8) * 255


def texture_suppress(gray, win=21, pct=70):
    """纹理抑制掩膜：标出草地、树叶这类高频杂乱区域，返回"可信区域"

    关键判据是**梯度方向一致性**，而非边缘强度。
    人工细长结构（栏杆、车架）局部梯度方向高度一致；
    草叶树叶的梯度方向杂乱无章。用结构张量的各向异性度量区分：
        coh = (λ1-λ2)/(λ1+λ2)，接近 1 为方向一致，接近 0 为杂乱。
    这是宽度法和密度法失效的根本原因所在，必须单独处理。
    """
    g = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    # 结构张量分量做窗口平均
    jxx = cv2.boxFilter(gx * gx, -1, (win, win))
    jyy = cv2.boxFilter(gy * gy, -1, (win, win))
    jxy = cv2.boxFilter(gx * gy, -1, (win, win))
    tmp = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coh = tmp / (jxx + jyy + 1e-8)
    thr = np.percentile(coh, pct)
    return (coh >= thr).astype(np.uint8) * 255, coh


def detect_curved_thin(gray, max_width=4, min_area=40, min_elong=4.0):
    """抓取曲线状细长结构（车轮辐条外圈、弯管）

    LSD 只认直线，辐条在图像上略带弧度、且互相交叠会被漏掉。
    这里用连通域的**伸长率**筛选：细长结构的
    (面积/骨架长度) 小而 (长轴/短轴) 大，草叶斑块则短而散。
    """
    edges = cv2.Canny(gray, 60, 160)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=1)
    dist = cv2.distanceTransform((fg > 0).astype(np.uint8), cv2.DIST_L2, 3)
    thin = ((dist > 0) & (dist <= max_width / 2.0)).astype(np.uint8)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(thin, 8)
    out = np.zeros_like(thin)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        # 伸长率：外接框长边/短边，并要求面积远小于外接框（细而非块状）
        elong = max(w, h) / max(min(w, h), 1)
        fill = area / float(max(w * h, 1))
        if elong >= min_elong and fill < 0.35:
            out[lab == i] = 1
    return out * 255


def filter_isolated_lines(gray, lines, max_width=9, min_ratio=0.55):
    """筛掉"物体边缘"，只留"孤立细杆"

    这是区分细长结构与大物体直边的关键判据，也是 LSD 单独使用时
    最大的缺陷来源（家具边缘、墙角线、地砖缝会被大量误检）。

    判据：沿线段法向两侧各偏移 d 采样，真正的细杆两侧都应"越过结构"
    进入背景，即两侧像素值都与线上像素显著不同；
    而物体边缘只有一侧变化，另一侧仍在同一表面上，值相近。

    Args:
        max_width: 细杆的最大宽度（像素），法向偏移取其一半再加余量
        min_ratio: 线段上满足"两侧皆异"的采样点比例下限
    Returns:
        keep: 保留的线段 (M,4)
    """
    h, w = gray.shape
    g = gray.astype(np.float32)
    off = max_width / 2.0 + 2.0
    keep = []
    for x1, y1, x2, y2 in lines:
        dx, dy = x2 - x1, y2 - y1
        L = np.hypot(dx, dy)
        if L < 1:
            continue
        # 法向单位向量
        nx, ny = -dy / L, dx / L
        n_s = max(int(L / 3), 6)
        t = np.linspace(0.15, 0.85, n_s)          # 避开端点
        px, py = x1 + dx * t, y1 + dy * t
        # 线上、法向两侧的采样坐标
        cx, cy = px, py
        ax, ay = px + nx * off, py + ny * off
        bx, by = px - nx * off, py - ny * off

        def sample(sx, sy):
            xi = np.clip(np.round(sx).astype(int), 0, w - 1)
            yi = np.clip(np.round(sy).astype(int), 0, h - 1)
            return g[yi, xi]

        vc, va, vb = sample(cx, cy), sample(ax, ay), sample(bx, by)
        # 两侧都与线上明显不同 -> 该点像"细杆"
        d_a, d_b = np.abs(va - vc), np.abs(vb - vc)
        thr = 18.0
        both = (d_a > thr) & (d_b > thr)
        if both.mean() >= min_ratio:
            keep.append([x1, y1, x2, y2])
    return np.array(keep, np.float32).reshape(-1, 4)


def thin_mask(img_bgr, min_len_ratio=0.04, max_width=4,
              coh_win=21, coh_pct=70, dilate=1,
              isolate=True, iso_width=9, iso_ratio=0.55,
              return_parts=False):
    """细长结构掩膜 = (LSD 线段 ∪ 曲线细结构) ∩ 方向一致区域

    与最初的三路并集方案相比做了两处修正（前者在自然场景失效，
    掩膜面积占比高达 60%，把草地树叶全部选中）：
      1. 去掉边缘密度法 —— 它在草地/树冠上响应最强，与目标反相关
      2. 引入梯度方向一致性做交集过滤 —— 这是区分"人工细长结构"
         和"自然细密纹理"的唯一可靠判据

    Returns:
        mask (uint8 0/255)，或 (mask, parts_dict)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    m_line_raw, lines = detect_lines(gray, min_len_ratio)
    m_curve = detect_curved_thin(gray, max_width)
    m_coh, coh = texture_suppress(gray, coh_win, coh_pct)

    # 孤立性筛选：剔除家具边缘/墙角线/地砖缝这类"大物体直边"
    n_raw = len(lines)
    if isolate and n_raw:
        lines = filter_isolated_lines(gray, lines, iso_width, iso_ratio)
    m_line = np.zeros_like(gray)
    for x1, y1, x2, y2 in lines:
        cv2.line(m_line, (int(round(x1)), int(round(y1))),
                 (int(round(x2)), int(round(y2))), 255, 3)

    # LSD 线段经孤立性筛选后已足够可信；曲线细结构召回噪声大，
    # 需再用梯度方向一致性过滤
    mask = (m_line > 0) | ((m_curve > 0) & (m_coh > 0))
    mask = mask.astype(np.uint8) * 255
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, k, iterations=dilate)

    if return_parts:
        return mask, {'line': m_line, 'line_raw': m_line_raw,
                      'curve': m_curve, 'coh': m_coh,
                      'n_lines': len(lines), 'n_lines_raw': n_raw}
    return mask


def mask_ratio(mask):
    """掩膜面积占比"""
    return float((mask > 0).sum()) / mask.size


def build_masks(img_dir, out_dir, names=None, max_side=None, **kw):
    """批量生成掩膜并保存为 png

    Returns:
        dict: name -> 面积占比
    """
    os.makedirs(out_dir, exist_ok=True)
    names = names or sorted(f for f in os.listdir(img_dir)
                            if f.lower().endswith(
                                ('.jpg', '.jpeg', '.png')))
    ratios = {}
    for nm in names:
        img = cv2.imread(os.path.join(img_dir, nm))
        if img is None:
            continue
        if max_side:
            h, w = img.shape[:2]
            s = max_side / max(h, w)
            if s < 1.0:
                img = cv2.resize(img, (int(w * s), int(h * s)),
                                 interpolation=cv2.INTER_AREA)
        m = thin_mask(img, **kw)
        cv2.imwrite(os.path.join(out_dir,
                                 os.path.splitext(nm)[0] + '.png'), m)
        ratios[nm] = mask_ratio(m)
    return ratios
