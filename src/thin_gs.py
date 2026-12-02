"""细长结构感知的致密化（方向一核心方法）。

问题机制（原版 gaussian_model.densify_and_split，约 409-433 行）：
    samples = torch.normal(mean=means, std=stds)   # 三轴等向采样
    new_scaling = get_scaling.repeat(N,1) / (0.8*N) # 三轴同时缩小
细长高斯（长轴 >> 短轴）分裂时，子高斯确实沿长轴散开，
但三个轴的尺度被一起除掉 0.8N —— 短轴越分越细。
栏杆、电线、辐条因此退化成针状或断成一串，这是可复现的退化路径。

本模块的改法（三点，可独立开关以便消融）：
  1) 定向分裂：细长高斯只沿长轴采样子位置（短轴 std 置零），
     子高斯只缩小长轴、保留短轴尺度 —— 细的东西分裂后仍然是细杆，
     不会越分越细。
  2) 细长区域降阈：细长高斯的梯度阈值乘以 thin_grad_scale (<1)，
     让它们更早获得分裂机会，而不是等到误差累积到糊成一片。
  3) 各向异性不惩罚：与 Effective Rank / Micro-Splatting 相反，
     本方法不压制各向异性，只约束其方向一致性（见 thin_reg）。

用法（不改动官方文件，运行时替换方法）：
    from thin_gs import install
    install(gaussians, thin_ratio=3.0, thin_grad_scale=0.6)
"""
import torch


def thin_axis_stats(scaling):
    """返回 (长轴索引, 细长比 s_max/s_mid)。

    用 s_max/s_mid 而非 s_max/s_min：真正的杆状结构是一长两短
    （prolate），而片状结构是两长一短（oblate）。s_max/s_min 无法
    区分这两者，会把墙面、地面这类片状高斯也判成细长。
    """
    s_sorted, s_idx = torch.sort(scaling, dim=1, descending=True)
    long_idx = s_idx[:, 0]
    ratio = s_sorted[:, 0] / (s_sorted[:, 1] + 1e-8)
    return long_idx, ratio


def directional_std(scaling, long_idx, is_thin):
    """构造采样用的各轴 std：细长高斯只在长轴上有 std，短轴置零。

    结果是子高斯沿杆的走向排开，而不是在三维上散成一团。
    """
    stds = scaling.clone()
    if is_thin.any():
        keep = torch.zeros_like(stds)
        rows = torch.arange(stds.shape[0], device=stds.device)
        keep[rows, long_idx] = stds[rows, long_idx]
        stds = torch.where(is_thin.unsqueeze(1), keep, stds)
    return stds


def split_scaling(scaling, long_idx, is_thin, N):
    """分裂后的新尺度：细长高斯只缩长轴，短轴原样保留。

    原版三轴同除 0.8N 是短轴退化的直接原因。
    """
    div = torch.full_like(scaling, 0.8 * N)
    if is_thin.any():
        thin_div = torch.ones_like(scaling)
        rows = torch.arange(scaling.shape[0], device=scaling.device)
        thin_div[rows, long_idx] = 0.8 * N
        div = torch.where(is_thin.unsqueeze(1), thin_div, div)
    return scaling / div


def install(gaussians, thin_ratio=3.0, thin_grad_scale=0.6,
            directional=True, keep_short=True, verbose=True):
    """把细长感知的 densify_and_split 装到实例上（不改官方源码）。

    thin_ratio        : s_max/s_mid 超过此值判为细长
    thin_grad_scale   : 细长高斯的梯度阈值缩放，<1 表示更早分裂
    directional       : 是否只沿长轴采样子位置（消融开关）
    keep_short        : 是否保留短轴尺度（消融开关）
    """
    from thin_split import make_split  # 延迟导入，避免循环依赖
    gaussians.thin_cfg = dict(thin_ratio=thin_ratio,
                              thin_grad_scale=thin_grad_scale,
                              directional=directional,
                              keep_short=keep_short)
    gaussians.densify_and_split = make_split(gaussians)
    if verbose:
        print(f'[thin_gs] 已启用细长感知致密化 {gaussians.thin_cfg}')
    return gaussians
