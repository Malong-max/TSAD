# -*- coding: utf-8 -*-
"""深度门控的位姿优化（本文方法）。

== 问题 ==
跨时段采集时，移动的阴影边缘在光度残差里与真实几何错位**形式相同**：
    几何错位 δ  =>  r(u) ≈ -∇I(u)·δ
    阴影移动 δs =>  r(u) ≈ -∇I(u)·δs
位姿优化器 g_ξ = Σ r(u)·∇I(u)ᵀ·J_ξ(u) 无法区分，会移动相机去对齐阴影。
实测（results/shadow_probe.json，30 个跨时段对）：强梯度处残差里
阴影侧占 36.0%，镜面高光侧只占 1.7%，相差 21 倍。所以要治的是阴影，
不是高光 —— 这一点与最初设想相反，是数据改的。

== 方法 ==
判别信号不能来自光度残差本身（二者同形），必须来自几何。
3DGS 光栅器免费输出深度图，于是用**相对深度梯度**做门控：

    w(u) = sigmoid( ( ||∇D(u)|| / D(u) - τ ) / β )

  - 几何边缘：深度不连续 => ||∇D||/D 大 => w→1，残差正常参与位姿更新
  - 阴影边缘：落在光滑表面 => ||∇D||/D ≈ 0 => w→0，残差不参与位姿更新
  - 除以 D 是为了尺度无关（3DGS 场景尺度任意，绝对深度梯度不可比）

关键设计：**责任分离**。被门控压掉的残差仍然参与高斯参数（颜色/SH）的
优化 —— 外观变化本来就该由外观参数拟合；只是不再参与位姿更新。
这是与外观解耦类方法（WildGaussians 等）的根本区别：那些方法改外观模型，
我们改梯度路由，二者可叠加。

== 文献位置（arXiv 检索 2026-09-26）==
gaussian splatting + specular + pose   7 篇，无同题
gaussian splatting + robust loss       0 篇
gaussian splatting + uncertainty+pose 33 篇，走不确定性建模而非深度几何门控
"""
import torch
import torch.nn.functional as F


def sobel(x):
    """x: (1,1,H,W) -> (gx, gy)，各 (1,1,H,W)。"""
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=x.device, dtype=x.dtype).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    xp = F.pad(x, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(xp, kx), F.conv2d(xp, ky)


def depth_gate(depth, tau=0.05, beta=0.02, dmin=1e-3, smooth=0):
    """由渲染深度算门控权重 w，形状 (1,H,W)，值域 (0,1)。

    depth  深度图或**逆深度图**皆可，(1,H,W) 或 (H,W)。
           官方光栅器 out['depth'] 实际返回的是 invdepths（1/z），仅命名如此。
           这里两者等价：|∇ρ|/ρ = |∇(1/z)|/(1/z) = (|∇z|/z²)·z = |∇z|/z，
           实测两种输入的门控最大差 1.97e-4（Sobel 离散化残差）。
           但凡公式里 z 显式出现的地方（如 gate_analysis 的像素雅可比）
           必须先取倒数，喂逆深度会全错。
    tau    阈值：相对深度梯度超过它算几何边缘
    beta   过渡带宽度，越小越接近硬门控
    smooth >0 时先对深度做均值平滑，抑制薄结构处的深度噪声

    门控**不参与反传到深度本身**（detach）：它是权重不是被优化量，
    否则优化器会去改几何来降低权重，那是作弊。
    """
    d = depth if depth.dim() == 3 else depth[None]
    d = d[None].detach()                      # (1,1,H,W)，切断梯度
    if smooth > 0:
        k = smooth * 2 + 1
        d = F.avg_pool2d(F.pad(d, (smooth,) * 4, mode='replicate'), k, 1)
    gx, gy = sobel(d)
    rel = torch.sqrt(gx * gx + gy * gy + 1e-12) / d.clamp(min=dmin)
    # 归一化 sigmoid：减去 rel=0 时的基线并重标定，使常深度平面严格给 0。
    # 不做这步时 sigmoid(-tau/beta) 会给平坦区留下 7.6% 的权重（实测），
    # 阴影落在大片平坦墙面上时，漏过去的权重总量足以带偏位姿。
    s0 = torch.sigmoid(torch.tensor(-tau / beta, device=d.device,
                                    dtype=d.dtype))
    w = (torch.sigmoid((rel - tau) / beta) - s0) / (1.0 - s0)
    return w.clamp(0.0, 1.0)[0]


def alpha_map(cam, g, pipe, render_fn):
    """累积不透明度图 (1,H,W)。光栅器不直接输出 alpha，用全白颜色渲一次得到。

    体渲染 C = Σ α_i T_i c_i，令所有 c_i = 1 且背景色为 0，则输出恰为
    Σ α_i T_i，即累积 alpha。这是零成本拿到 alpha 的办法，不用改 CUDA。

    用途：深度图在半透明高斯堆叠处会出现**伪不连续**，门控若信任这些伪边缘，
    等于把噪声当信号放大。alpha 低的像素深度不可信，应当压掉。
    """
    n = g.get_xyz.shape[0]
    white = torch.ones(n, 3, device=g.get_xyz.device, dtype=g.get_xyz.dtype)
    with torch.no_grad():
        out = render_fn(cam, g, pipe, torch.zeros(3, device=white.device),
                        override_color=white)
    return out['render'][:1].clamp(0.0, 1.0)


def confidence(alpha, amin=0.75, abeta=0.05):
    """深度置信度：alpha 足够高才信这个像素的深度。软阈值，避免硬边。"""
    return torch.sigmoid((alpha - amin) / abeta).clamp(0.0, 1.0)


def gated_loss(render, gt, depth, tau=0.05, beta=0.02, crop=40,
               smooth=0, floor=0.0):
    """门控后的 L1 光度损失，用于位姿更新。

    floor 给权重设下限，避免整幅图权重全为 0 时梯度消失（数值保护）。
    返回 (loss, 权重均值) —— 后者用于监控门控是否退化成全通/全阻。
    """
    w = depth_gate(depth, tau, beta, smooth=smooth)
    if floor > 0:
        w = w.clamp(min=floor)
    c = crop
    if c > 0:
        render, gt, w = (render[:, c:-c, c:-c], gt[:, c:-c, c:-c],
                         w[:, c:-c, c:-c])
    num = (w * torch.abs(render - gt)).sum()
    den = w.sum() * render.shape[0] + 1e-8
    return num / den, float(w.mean())
