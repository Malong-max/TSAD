"""纯 PyTorch 的可微 3D 高斯前向渲染器，专用于测试时位姿优化。

== 为什么不用官方光栅化器 ==
官方 diff_gaussian_rasterization 的预编译包是 cp311，本机 Python 3.14，装不上，
也没有 conda 环境可切。但真 se3 优化只需要"位姿 -> 图像"这条可微通路，
不需要官方的 tile-based 加速实现。本文件用标准的 EWA splatting 公式
自己实现一遍，纯 torch 算子，对相机位姿可微。

== 与官方实现的差异（必须诚实记录，因为会影响结论口径）==
1. 排序：官方按 tile 内深度排序做精确 alpha 合成；这里按全图深度排序后
   做逐高斯顺序合成的近似（分块累加），结果会有微小差异。
2. 球谐：完整实现到 3 阶，与官方一致。
3. 抗锯齿/低通：官方在 2D 协方差上加 0.3 像素的膨胀，这里照做。
4. 背景：与 cfg_args 一致（white_background=False -> 黑底）。
因此本渲染器的绝对 PSNR 与官方 render.py 会有差距，
**所以一切结论都用"同一渲染器下的 before/after 之差"，绝不跨渲染器比较绝对值。**
这一点是整个验证的口径基础。

用途：给定点云 + 相机内参 + 可优化的 se3 增量，输出图像，对 se3 求梯度。
"""

import numpy as np
import torch

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
      0.3731763325901154, -0.4570457994644658, 1.445305721320277,
      -0.5900435899266435]


def eval_sh(deg, sh, dirs):
    """球谐求值，与官方 utils/sh_utils.py 逐项对齐。sh: (N,K,3)"""
    r = C0 * sh[:, 0]
    if deg == 0:
        return r
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    r = r - C1 * y * sh[:, 1] + C1 * z * sh[:, 2] - C1 * x * sh[:, 3]
    if deg == 1:
        return r
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    r = (r + C2[0] * xy * sh[:, 4] + C2[1] * yz * sh[:, 5]
         + C2[2] * (2.0 * zz - xx - yy) * sh[:, 6]
         + C2[3] * xz * sh[:, 7] + C2[4] * (xx - yy) * sh[:, 8])
    if deg == 2:
        return r
    r = (r + C3[0] * y * (3 * xx - yy) * sh[:, 9]
         + C3[1] * xy * z * sh[:, 10]
         + C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
         + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
         + C3[4] * x * (4 * zz - xx - yy) * sh[:, 13]
         + C3[5] * z * (xx - yy) * sh[:, 14]
         + C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return r


def quat_to_R(q):
    """官方存的是 (w,x,y,z) 且未归一化，必须先归一化"""
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(-1, 3, 3)


def cov3d(scale, rot):
    """Sigma = R S S^T R^T，scale 已是 exp 后的实际尺度"""
    R = quat_to_R(rot)
    M = R * scale.unsqueeze(1)          # R @ diag(s)
    return M @ M.transpose(1, 2)


def so3_exp(w):
    """se3 的旋转部分，Rodrigues。w: (3,)"""
    th = w.norm() + 1e-12
    k = w / th
    K = torch.zeros(3, 3, dtype=w.dtype, device=w.device)
    K = K + torch.stack([
        torch.stack([torch.zeros_like(k[0]), -k[2], k[1]]),
        torch.stack([k[2], torch.zeros_like(k[0]), -k[0]]),
        torch.stack([-k[1], k[0], torch.zeros_like(k[0])]),
    ])
    I = torch.eye(3, dtype=w.dtype, device=w.device)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def load_ply(path, device='cuda', sh_deg=3):
    """读官方格式的 point_cloud.ply。返回已激活的参数（scale 取 exp，opacity 取 sigmoid）"""
    from plyfile import PlyData
    d = PlyData.read(path)['vertex']
    n = len(d['x'])
    xyz = np.stack([d['x'], d['y'], d['z']], 1).astype(np.float32)
    op = np.asarray(d['opacity']).astype(np.float32)[:, None]
    sc = np.stack([d['scale_%d' % i] for i in range(3)], 1).astype(np.float32)
    ro = np.stack([d['rot_%d' % i] for i in range(4)], 1).astype(np.float32)
    dc = np.stack([d['f_dc_%d' % i] for i in range(3)], 1).astype(np.float32)
    k = (sh_deg + 1) ** 2
    ex = np.zeros((n, k - 1, 3), np.float32)
    nrest = sum(1 for p in d.properties if p.name.startswith('f_rest_'))
    if nrest:
        r = np.stack([d['f_rest_%d' % i] for i in range(nrest)], 1)
        # 官方存储是 (3, k-1) 展平，需转置回 (k-1, 3)
        ex = r.reshape(n, 3, nrest // 3).transpose(0, 2, 1).astype(np.float32)
    sh = np.concatenate([dc[:, None, :], ex], 1)
    t = lambda a: torch.from_numpy(a).to(device)
    return dict(xyz=t(xyz), sh=t(sh), n=n,
                scale=torch.exp(t(sc)), opacity=torch.sigmoid(t(op)),
                rot=t(ro))


def render(g, R, T, fx, fy, W, H, bg=0.0, sh_deg=3, chunk=None):
    """按给定 W2C 位姿渲染。R:(3,3) T:(3,) 均为 torch 张量，对它们可微。

    坐标约定与官方一致：COLMAP 风格，相机看 +z，
    cameras.json 里存的 rotation/position 是 C2W，调用方负责转成 W2C。
    """
    xyz, sh, sc, op = g['xyz'], g['sh'], g['scale'], g['opacity']
    cam = xyz @ R.T + T                      # (N,3) 相机系
    z = cam[:, 2]
    vis = z > 0.2
    if vis.sum() == 0:
        return torch.zeros(3, H, W, device=xyz.device) + bg
    cam, z = cam[vis], z[vis]
    iz = 1.0 / z
    u = fx * cam[:, 0] * iz + W * 0.5
    v = fy * cam[:, 1] * iz + H * 0.5

    # 2D 协方差：J Sigma J^T，J 是透视投影的雅可比
    S3 = cov3d(sc[vis], g['rot'][vis])
    S3 = R @ S3 @ R.T
    zer = torch.zeros_like(iz)
    J = torch.stack([
        torch.stack([fx * iz, zer, -fx * cam[:, 0] * iz * iz], 1),
        torch.stack([zer, fy * iz, -fy * cam[:, 1] * iz * iz], 1),
    ], 1)                                     # (N,2,3)
    S2 = J @ S3 @ J.transpose(1, 2)
    # 官方的 0.3 像素低通，防止极小高斯走样
    S2 = S2 + torch.eye(2, device=S2.device) * 0.3

    det = S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] * S2[:, 1, 0]
    ok = det > 1e-10
    if ok.sum() == 0:
        return torch.zeros(3, H, W, device=xyz.device) + bg
    # 3-sigma 半径决定每个高斯影响的像素范围
    tr = 0.5 * (S2[:, 0, 0] + S2[:, 1, 1])
    lam = tr + torch.sqrt(torch.clamp(tr * tr - det, min=0)) + 1e-9
    rad = torch.ceil(3.0 * torch.sqrt(lam))

    dirs = xyz[vis] - (-R.T @ T)              # 相机中心指向高斯
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-9)
    col = torch.clamp(eval_sh(sh_deg, sh[vis], dirs) + 0.5, min=0.0)

    keep = ok & (rad > 0) & (rad < max(W, H))
    return _composite(u[keep], v[keep], S2[keep], det[keep], rad[keep],
                      col[keep], op[vis][keep, 0], z[keep], W, H, bg, chunk)


def _composite(u, v, S2, det, rad, col, al, z, W, H, bg, chunk):
    """按深度排序做 alpha 合成。

    4GB 显存下的做法：不建 tile 索引（实现复杂且易错），
    改成按"高斯的像素影响半径"分桶，每桶用固定的 patch 大小做
    gather-scatter。小半径高斯占绝大多数，所以总开销可控。
    """
    dev = u.device
    order = torch.argsort(z)                  # 近到远
    u, v, S2, det, rad = u[order], v[order], S2[order], det[order], rad[order]
    col, al = col[order], al[order]

    out = torch.zeros(H, W, 3, device=dev)
    Tr = torch.ones(H, W, device=dev)         # 透射率
    # 协方差逆（2x2 解析逆）
    ia = S2[:, 1, 1] / det
    ib = -S2[:, 0, 1] / det
    ic = S2[:, 0, 0] / det

    R_MAX = int(rad.max().item())
    buckets = [b for b in [2, 4, 8, 16, 32, 64, 128, 256, 512] if b <= R_MAX * 2]
    buckets.append(max(R_MAX, 1))
    lo = 0
    for hi in buckets:
        m = (rad > lo) & (rad <= hi)
        if m.sum() == 0:
            lo = hi
            continue
        # 该桶内按顺序分块处理，保持深度顺序 -> alpha 合成才正确
        idx = torch.nonzero(m, as_tuple=True)[0]
        k = int(hi)
        step = max(1, (chunk or 4096) // max(1, (2 * k + 1)))
        d = torch.arange(-k, k + 1, device=dev, dtype=torch.float32)
        for s in range(0, len(idx), step):
            j = idx[s:s + step]
            cu, cv = u[j], v[j]
            px = torch.round(cu)[:, None] + d[None, :]     # (B,2k+1)
            py = torch.round(cv)[:, None] + d[None, :]
            dx = px - cu[:, None]
            dy = py - cv[:, None]
            # 高斯指数项，外积成 (B, 2k+1, 2k+1)
            e = (-0.5 * (ia[j][:, None, None] * dx[:, None, :] ** 2
                         + ic[j][:, None, None] * dy[:, :, None] ** 2)
                 - ib[j][:, None, None] * dx[:, None, :] * dy[:, :, None])
            a = al[j][:, None, None] * torch.exp(torch.clamp(e, max=0.0))
            a = torch.clamp(a, max=0.999)
            xi = px.long().clamp(0, W - 1)
            yi = py.long().clamp(0, H - 1)
            inb = ((px >= 0) & (px < W))[:, None, :] & \
                  ((py >= 0) & (py < H))[:, :, None]
            a = a * inb
            flat = (yi[:, :, None] * W + xi[:, None, :]).reshape(-1)
            # 逐高斯顺序合成：桶内 B 个高斯共享同一透射率快照，
            # 这是对精确合成的近似（见模块 docstring 第 1 条）
            t = Tr.reshape(-1)[flat].reshape(a.shape)
            w = (a * t).reshape(-1)
            cc = col[j][:, None, None, :].expand(-1, a.shape[1], a.shape[2], 3)
            out = out.reshape(-1, 3).index_add(
                0, flat, w[:, None] * cc.reshape(-1, 3)).reshape(H, W, 3)
            # 透射率：T *= (1-a)。index_add 只能加，所以在 log 域累加 log(1-a)
            lg = torch.log(torch.clamp(1.0 - a, min=1e-6)).reshape(-1)
            acc = torch.zeros(H * W, device=dev).index_add(0, flat, lg)
            Tr = Tr * torch.exp(acc).reshape(H, W)
        lo = hi
    out = out + Tr[:, :, None] * bg
    return out.permute(2, 0, 1).clamp(0, 1)
