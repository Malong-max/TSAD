"""方法：针状高斯的细长几何对齐（docs/thin_absolute.md 的 M1~M5）。

靶子由诊断唯一确定，不是猜的：
  1 recall 损失 69~80% 是结构性的（位置抖动、断开），不是对比度衰减
    => 方法要管的是"位置与连续性"，不是"把细线提亮"。
  2 把全部高斯压成各向同性只掉 0.129 dB => 基线里 72% 的针状高斯**不承力**，
    朝向是优化残留。Effective Rank / Spectral-GS 能无痛压针状正是因为这个。
    => 方法方向是反过来的：不保护针状、也不压针状，而是**让针状对齐细长几何**。

怎么对齐（关键设计决定）：
不用 atan2 取主轴角、也不做特征分解（两者在近各向同性处梯度都不稳）。
直接用瑞利商形式：
    L_align = 1 - (t^T Σ2D t) / (tr(Σ2D) + eps)
t 是该高斯中心所在像素处的**脊切向**（单位向量）。这一个项同时管两件事：
  - 主轴偏离 t  => 分子取到小特征值 => L 大
  - 近各向同性  => 比值趋近 0.5    => L 中等，仍被推向各向异性
全程只有 2x2 的乘加，无分解、无反三角，对 scaling / rotation / xyz 都可微。

Σ2D 按官方 computeCov2D 的口径算：Σ2D = J W Σ3D W^T J^T，取左上 2x2。
W 取 world_view_transform 的旋转块，J 是针孔投影雅可比。
**相机侧不求梯度**（本方向位姿是干净的，不优化相机），
故不踩 [[3dgs-se3-proxy-gotchas]] 里"官方光栅器相机矩阵不可微"那个坑。

脊切向取自 GT 图：ridge_scalespace 返回的 (vx,vy) 是脊**法向**
（ridge_profile 沿它取跨脊剖面），所以切向 = (-vy, vx)。
这里一律用 GT 图算，不用渲染图 —— 用渲染图等于让已经糊掉的结构
自己决定在哪对齐，糊得越厉害越"对齐"（同 ridge_profile 的硬约束 1）。
"""
import os
import numpy as np
import torch

EPS = 1e-8


def _tangent_from_gt(gray_u8, k_sigma, max_width=6.0, min_strength_pct=97.0,
                     min_len=10.0, min_elong=3.0):
    """从 GT 灰度图算 (细长掩膜, 切向角 uint8)。

    角度用 uint8 存：0..255 映射 [0,pi)，量化步长 0.70 度。
    对齐损失里方向是无符号的（用 t^T Σ t），所以只需半圆。
    精度核算：0.70 度的角误差让 cos^2 掉 1.5e-4，远小于 M1 门槛对应的量。
    """
    import ridge_thin as RT
    # thin_mask 内部已调 refine_thin，并把 ridge_scalespace 的结果一并返回，
    # 复用它可省掉一次多尺度 Hessian（约 2 秒/帧），且保证掩膜与方向场
    # 来自**同一次**尺度选择 —— 分两次算会在 argmax 边界上错位。
    m, _w, sp = RT.thin_mask(gray_u8, k_sigma, max_width=max_width,
                             min_strength_pct=min_strength_pct)
    # 切向 = 法向转 90 度
    tx, ty = -sp['vy'], sp['vx']
    q = _quant_ang(tx, ty)
    # M5 朴素对照用的方向场：图像梯度的正交方向（等值线切向），
    # 不做多尺度脊检测。掩膜与脊模式**完全相同**，只换方向来源，
    # 这样对照只变"方向信息从哪来"这一个因素。
    import cv2
    g = gray_u8.astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    qg = _quant_ang(-gy, gx)
    return m.astype(bool), q, qg


QN = 65535          # 方向量化级数（uint16）


def _quant_ang(tx, ty):
    """方向场量化成 uint16，0..QN 映射 [0,pi)，步长 0.0027 度。

    对齐损失用 t^T Σ t，方向无符号，故只需半圆。
    为什么不用 uint8：uint8 步长 0.70 度，自检 C4 实测损失偏差 4.0e-3，
    与 M2 要测的 swell 变化量（0.04 量级）比不够干净。uint16 把偏差压到
    1e-5 量级，代价只是缓存从 4 MB/视角变 8 MB/视角（npz 压缩后更小）。
    """
    ang = np.mod(np.arctan2(ty, tx), np.pi)
    return np.rint(ang / np.pi * QN).astype(np.uint16)


def build_cache(cams, k_sigma, cache_dir, max_width=6.0, verbose=True):
    """对每个训练视角预计算脊掩膜与切向，落盘复用。

    为什么要缓存：脊检测是 CPU 多尺度 Hessian + 连通域细化，单帧约 2.7 秒
    （见 [[3dgs-thin-premise-established]] 的性能坑），30000 iter 里重算
    会把训练时间整体吃掉。每视角两张图，uint8，1080p 约 4 MB。
    """
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for i, cam in enumerate(cams):
        p = os.path.join(cache_dir, '%s.npz' % cam.image_name)
        if os.path.exists(p):
            z = np.load(p)
            out[cam.image_name] = (z['m'], z['q'], z['qg'])
            continue
        img = (cam.original_image.detach().cpu().numpy() * 255.0)
        gray = np.rint(np.clip(
            0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2],
            0, 255)).astype(np.uint8)
        m, q, qg = _tangent_from_gt(gray, k_sigma, max_width=max_width)
        np.savez_compressed(p, m=m, q=q, qg=qg)
        out[cam.image_name] = (m, q, qg)
        if verbose:
            print('[thin_align] cache %d/%d %s thin=%.3f%%'
                  % (i + 1, len(cams), cam.image_name, 100.0 * m.mean()),
                  flush=True)
    return out


def project_centers(xyz, cam):
    """只把高斯中心投到像素坐标，用来做命中筛选。无梯度、无协方差。

    为什么要单独一个函数：第一版 align_loss 对**全部**高斯算 Σ2D 再筛，
    烟测实测训练从 50 it/s 掉到 8.9 it/s（慢 5.6 倍），瓶颈是
    build_rotation 的 (N,3,3) 和两次 (N,2,3)@(N,3,3) 批量矩阵乘。
    细长掩膜只占画面约 2%，先筛后算能把参与计算的高斯降两个数量级。
    教训同 [[feedback-cost-scales-with-resolution]]：开销要实测，别估。
    """
    W = cam.world_view_transform[:3, :3].detach()
    t3 = cam.world_view_transform[3, :3].detach()
    pc = xyz.detach() @ W + t3
    tz = pc[:, 2]
    fx, fy = _focal(cam)
    iz = 1.0 / torch.clamp(tz, min=0.2)
    u = pc[:, 0] * fx * iz + cam.image_width * 0.5
    v = pc[:, 1] * fy * iz + cam.image_height * 0.5
    return tz, u, v


def _focal(cam):
    fx = cam.image_width / (2.0 * float(np.tan(cam.FoVx * 0.5)))
    fy = cam.image_height / (2.0 * float(np.tan(cam.FoVy * 0.5)))
    return fx, fy


def cov2d(xyz, scaling, rot_q, cam, scale_mod=1.0):
    """按官方 computeCov2D 口径算屏幕空间 2x2 协方差，返回 (a,b,c,tz,u,v)。

    a,b,c 是 Σ2D=[[a,b],[b,c]]；tz 是相机坐标深度；u,v 是像素坐标。
    相机量全部 detach：本方向不优化位姿。
    传入的 xyz/scaling/rot_q 可以是**子集**（见 project_centers 的说明）。
    """
    from utils.general_utils import build_rotation
    W = cam.world_view_transform[:3, :3].detach()     # 已转置过，右乘约定
    t3 = cam.world_view_transform[3, :3].detach()
    pc = xyz @ W + t3                                 # (N,3) 相机坐标
    tz = pc[:, 2]
    tanx = float(np.tan(cam.FoVx * 0.5))
    tany = float(np.tan(cam.FoVy * 0.5))
    fx, fy = _focal(cam)
    # 官方会把 tx/tz, ty/tz 夹到视锥内再算 J，照抄以保持口径一致
    zc = torch.clamp(tz, min=0.2)
    lx = torch.clamp(pc[:, 0] / zc, -1.3 * tanx, 1.3 * tanx) * zc
    ly = torch.clamp(pc[:, 1] / zc, -1.3 * tany, 1.3 * tany) * zc
    iz = 1.0 / zc
    # J 的两行：d(u,v)/d(x,y,z)
    j00, j02 = fx * iz, -fx * lx * iz * iz
    j11, j12 = fy * iz, -fy * ly * iz * iz
    R = build_rotation(rot_q)                         # (N,3,3)
    S = scaling * scale_mod
    M = R * S.unsqueeze(1)                            # R @ diag(S)
    C = M @ M.transpose(1, 2)                         # Σ3D
    # T = J @ W^T   (W 是右乘约定，世界->相机的旋转是 W^T 的转置关系)
    Wt = W.t()
    t0 = j00.unsqueeze(1) * Wt[0] + j02.unsqueeze(1) * Wt[2]
    t1 = j11.unsqueeze(1) * Wt[1] + j12.unsqueeze(1) * Wt[2]
    T = torch.stack([t0, t1], 1)                      # (N,2,3)
    S2 = T @ C @ T.transpose(1, 2)                    # (N,2,2)
    u = pc[:, 0] * fx * iz + cam.image_width * 0.5
    v = pc[:, 1] * fy * iz + cam.image_height * 0.5
    return S2[:, 0, 0], S2[:, 0, 1], S2[:, 1, 1], tz, u, v


def align_loss(gaussians, cam, cache, mode='ridge', generator=None,
               aniso_floor=0.0):
    """对落在细长掩膜内的高斯施加瑞利商对齐损失。

    mode: 'ridge' 用 GT 脊切向（本文方法）
          'rand'  随机切向（M5 阴性对照）
          'grad'  图像梯度的正交方向（M5 朴素对照，不做多尺度脊检测）
    返回 (loss, n_hit)。无命中时返回 0 张量，调用方不必特判。
    """
    m, q, qg = cache[cam.image_name]
    if mode == 'grad':
        q = qg
    xyz = gaussians.get_xyz
    dev = xyz.device
    # 第一步：无梯度筛选命中掩膜的高斯（便宜）
    with torch.no_grad():
        tz, u, v = project_centers(xyz, cam)
        H, W_ = m.shape
        iu = u.round().long()
        iv = v.round().long()
        ok = ((tz > 0.2) & (iu >= 0) & (iu < W_)
              & (iv >= 0) & (iv < H))
        if not bool(ok.any()):
            return xyz.sum() * 0.0, 0
        hit = ok.clone()
        mt = _as_tensor(m, dev, cache, cam.image_name, 'm')
        hit[ok] = mt[iv[ok], iu[ok]]
        idx = hit.nonzero(as_tuple=True)[0]
        n = int(idx.numel())
        if n == 0:
            return xyz.sum() * 0.0, 0
        ang_src = None
        if mode != 'rand':
            qt = _as_tensor(q, dev, cache, cam.image_name,
                            'qg' if mode == 'grad' else 'q')
            ang_src = qt[iv[idx], iu[idx]].float() / float(QN) * np.pi
    # 第二步：只对命中的子集算 Σ2D（贵，但 n 已降两个数量级），保留梯度
    a, b, c, _, _, _ = cov2d(xyz[idx], gaussians.get_scaling[idx],
                             gaussians.get_rotation[idx], cam)
    if mode == 'rand':
        ang = torch.rand(n, device=dev, generator=generator) * np.pi
    else:
        ang = ang_src
    tx, ty = torch.cos(ang), torch.sin(ang)
    num = tx * tx * a + 2.0 * tx * ty * b + ty * ty * c
    r = num / (a + c + EPS)
    if aniso_floor > 0:
        r = torch.clamp(r, max=1.0 - aniso_floor)
    return (1.0 - r).mean(), n


_GPU_CACHE = {}


def _as_tensor(arr, dev, cache, name, key):
    """把掩膜/方向场常驻 GPU，避免每 iter 从 numpy 搬一次。

    1080p 的 uint16 方向场单张 4 MB，一个视角两张加掩膜约 6 MB。
    全部视角常驻会吃掉显存（31 视角约 190 MB），故按 (视角,键) 做 LRU 上限。
    """
    k = (name, key)
    t = _GPU_CACHE.get(k)
    if t is None:
        if len(_GPU_CACHE) > 24:
            _GPU_CACHE.pop(next(iter(_GPU_CACHE)))
        a = np.ascontiguousarray(arr)
        # torch 有 uint16 dtype 但 index_cuda 不支持它（实测 RuntimeError:
        # "index_cuda" not implemented for 'UInt16'），故方向场一律转 int32。
        if a.dtype == np.uint16:
            a = a.astype(np.int32)
        t = torch.from_numpy(a).to(dev)
        _GPU_CACHE[k] = t
    return t
