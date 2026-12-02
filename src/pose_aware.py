"""位姿误差感知的联合优化：尺度下限 + 渐进频率 + 位姿抖动采样。

三条机制迁到"带噪 COLMAP 位姿"这个设定上，各自针对一条已实测的事实。

## 依据的实测事实（docs/STEP3_方向A前提确认.md）

1. 联合优化后残余位姿误差 **0.1164 度**，已确认无便宜办法再降
2. 损失集中在细结构：GT 梯度四分档 PSNR 差 1.231/2.048/3.318/4.271，比值 3.47
3. 高斯**形状**与干净模型几乎相同（几何平均 −1.88%），所以是**位置**错了

## 机制 A：位姿误差感知的尺度下限（核心，本文的推导）

事实 3 说位置错了。位置错位对高斯的伤害取决于"错位量 / 高斯自身尺寸"：一个
投影半径 0.5 像素的高斯被推移 1 像素，等于完全脱靶；投影半径 20 像素的推移
1 像素几乎无损。这正是事实 2 里 3.47 倍的来源。

所以给每个高斯一个**由位姿误差决定的尺寸下限**：比这更细的结构，在当前位姿
精度下本就无法稳定表达，强行表达只会每个视角都摆错位置。

下限怎么算（这是我们自己的推导，不是照搬 SA-GS 的抗锯齿公式）：
相机旋转误差 eps_rot（弧度）在像素平面造成的位移，与深度无关：

    d_pix = eps_rot * f                     (f 为焦距，像素)

平移误差 eps_t 造成的位移与深度成反比：

    d_pix = eps_t * f / z                   (z 为该高斯的相机系深度)

两者独立，按平方和合成，得到该高斯处的**预期错位量**：

    d_i = f * sqrt(eps_rot^2 + (eps_t / z_i)^2)

要求高斯的投影半径不小于错位量的 tau 倍，换算回世界尺度（投影半径
r_pix = s_world * f / z，所以 s_world = r_pix * z / f）：

    s_min_i = tau * d_i * z_i / f = tau * z_i * sqrt(eps_rot^2 + (eps_t/z_i)^2)

注意 f 被约掉了 —— 下限只依赖深度和位姿误差，不依赖相机内参，这让它在不同
数据集间可迁移。eps_rot / eps_t 用训练中实测的残余位姿误差，不需要 GT。

## 机制 B：渐进频率（迁自 FreGS）

我此前的失败方法 pose_wf.py 是**逐相机**估可信度来加权高频，根因是位姿可信度
无法从优化轨迹估计（末期抖动只有 6.2e-8，测的是学习率残余）。这里改成**全局
按迭代推进**：早期只用低频监督，随位姿收敛逐步放开高频。不需要估任何逐相机量，
避开了那个致命缺陷。

## 机制 C：位姿抖动采样（迁自 Robust GS）

把位姿当分布而非点估计：训练时对位姿加一个幅度等于残余误差的随机扰动。高斯被迫
学一个对位姿抖动免疫的表示。与 probe_frozen 否掉的"限制高斯自由度"方向相反 ——
那是削弱高斯，这是加强监督的鲁棒性。开销最大，放最后开。

## 三者为什么能叠加而不冲突

A 作用于渲染的 scales（空间分辨率下限），B 作用于损失的频带（时间课程），
C 作用于位姿输入（数据增广）。三条互不重叠，可独立开关做消融。
"""
import math

import torch


def depth_of(means3D, viewmatrix):
    """高斯在相机系的深度 z。

    viewmatrix 是 3DGS 的 world_view_transform，**已转置**（行向量约定），
    所以 z = xyz @ vm[:3, 2] + vm[3, 2]，不是取第三行。取错会得到一个量级
    相近但错误的深度，静默污染整个下限。
    """
    return means3D @ viewmatrix[:3, 2] + viewmatrix[3, 2]


def scale_floor(means3D, viewmatrix, eps_rot, eps_t, tau, z_min=0.01):
    """逐高斯的世界尺度下限 s_min_i。见模块文档的推导。

    eps_rot 弧度，eps_t 世界单位，tau 为安全系数。
    """
    z = depth_of(means3D, viewmatrix).clamp_min(z_min)
    return tau * z * torch.sqrt(eps_rot * eps_rot + (eps_t / z) ** 2)


# tau 的校准（本地 CPU 自检得出，勿改成 1.0）
#
# 推导给出的是"投影半径不小于错位量的 tau 倍"，tau=1 字面上合理，但实测
# truck 场景（radius 5.848, 残余 0.1164 度 / 0.00185R）下 tau=1 的下限是
# 0.011~0.027，而 base 高斯的几何均值只有 0.00312、最小轴中位数 0.00044 ——
# 下限比典型高斯还大 3.5~8.5 倍，直接跑会把几乎所有高斯撑成糊团，PSNR 崩。
#
# 原因是平移项占主导：z=1 处 eps_t/z = 0.0108 是 eps_rot = 0.00203 的 5 倍。
# 推导本身没错，是"完全不脱靶"这个要求过强 —— 部分脱靶仍能贡献正确的平均
# 颜色。tau 的实际含义是允许的脱靶比例。
#
# tau=0.05 时下限 0.00055(z=1) ~ 0.00133(z=12)，横跨最小轴中位数的 1.2~3 倍，
# 只抬起最细的那批高斯，这是想要的。tau=0.1 作为更激进的一档备用。
TAU_DEFAULT = 0.05


def apply_floor(scales, means3D, viewmatrix, eps_rot, eps_t, tau):
    """把下限施加到 scales 上，返回新的 scales。

    用 clamp_min 而不是加法：加法会把本来就粗的高斯也一起撑大，那正是
    gauss_stats 证明无效的"膨胀"方向。clamp 只抬起过细的那些，粗的不动。

    梯度能通过 clamp_min 回到未被截断的高斯，被截断的那些该位置梯度为零 ——
    这是想要的：它们的尺度已由位姿精度决定，不该再被光度损失推小。
    """
    fl = scale_floor(means3D, viewmatrix, eps_rot, eps_t, tau)
    return torch.maximum(scales, fl.unsqueeze(1))


def patch_freq_loss(cfg, STATE):
    """机制 B：把 l1_loss 换成渐进频率版（全局课程，非逐相机）。

    与已失败的 pose_wf.patch_loss 的区别只有一处，但是决定性的：权重来自
    迭代数而非逐相机抖动估计。pose_wf 失败的根因是末期 jitter 只有 6.2e-8，
    测的是学习率残余，相对比值成了噪声，等于随机压掉 38% 相机的高频监督。
    全局课程不估任何逐相机量，没有这个失效模式。
    """
    import utils.loss_utils as LU
    import pose_wf
    orig = LU.l1_loss
    k1d = pose_wf.gauss_kernel1d(cfg.wf_sigma, 'cuda')
    STATE['pa_log'] = []

    def l1_patched(net, gt):
        it = STATE['iteration']
        if STATE.get('cur_idx') is None or net.dim() != 3:
            return orig(net, gt)     # 测试集评估走原始实现
        a = freq_ratio(it, cfg.pa_start, cfg.pa_freq_full)
        if a >= 0.999:
            return orig(net, gt)
        lo_i = pose_wf.lowpass(net, k1d)
        lo_g = pose_wf.lowpass(gt, k1d)
        if it % 2000 == 0 and len(STATE['pa_log']) < 40:
            STATE['pa_log'].append(dict(iter=it, freq_ratio=a))
        return orig(lo_i, lo_g) + a * orig(net - lo_i, gt - lo_g)

    LU.l1_loss = l1_patched
    print('[pose_aware] 渐进频率已启用：{} -> {} 步内从纯低频放开到全频'.format(
        cfg.pa_start, cfg.pa_freq_full))


def freq_ratio(it, start, full):
    """机制 B 的高频放开比例，0 到 1。

    余弦而非线性：位姿收敛本身是余弦衰减的学习率驱动的，让频带放开与之同形，
    避免在位姿还在大幅移动时就给满高频监督。
    """
    if it >= full:
        return 1.0
    if it <= start:
        return 0.0
    p = (it - start) / float(full - start)
    return 0.5 * (1.0 - math.cos(math.pi * p))


class JitterWrap:
    """机制 C：包住 CameraPoseDelta，让 get() 返回抖动后的位姿。

    做成包装类而不是直接改 delta.w：抖动是**前向数据增广**，绝不能进优化器
    状态或被 backward 累进参数。这里只在 get() 的返回值上叠噪声，delta 本身
    的 w/t 不动，梯度照常回到未抖动的参数上（噪声对参数的偏导是恒等，所以
    梯度仍然正确，只是被评估在一个抖动过的点上 —— 这正是鲁棒训练想要的）。

    has/uid2idx/apply_to_gaussians 都转发，所以对 render_with_delta 透明。
    """

    def __init__(self, delta, eps_rot, eps_t):
        self.d = delta
        self.eps_rot = eps_rot
        self.eps_t = eps_t

    def has(self, uid):
        return self.d.has(uid)

    @property
    def uid2idx(self):
        return self.d.uid2idx

    def get(self, uid):
        dR, dt = self.d.get(uid)
        # 在 SO(3) 上叠一个小扰动：左乘 exp(nw)。幅度是 eps 量级（约 0.002
        # 弧度），一阶近似足够，不必再做正交化。
        nw = torch.randn(3, device=dt.device) * (self.eps_rot / 1.6)
        nt = torch.randn(3, device=dt.device) * (self.eps_t / 1.6)
        K = torch.zeros(3, 3, device=dt.device)
        K[0, 1], K[0, 2] = -nw[2], nw[1]
        K[1, 0], K[1, 2] = nw[2], -nw[0]
        K[2, 0], K[2, 1] = -nw[1], nw[0]
        dR_j = torch.eye(3, device=dt.device) + K
        return dR_j @ dR, dt + nt

    def apply_to_gaussians(self, uid, xyz, quat, viewmatrix):
        """必须复用**本类**的 get()，不能转发给 self.d。

        CameraPoseDelta.apply_to_gaussians 内部第一行就是 self.get(uid)，
        转发过去会拿到未抖动的位姿，机制 C 静默失效（不报错、指标略变，
        很难发现）。这里照抄它的几何推导，只把 dR/dt 换成抖动后的值。
        """
        from pose_opt import quat_mul, rotmat_to_quat
        dR, dt = self.get(uid)
        R = viewmatrix[:3, :3].transpose(0, 1)
        T = viewmatrix[3, :3]
        A = R.transpose(0, 1) @ dR @ R
        b = R.transpose(0, 1) @ (dR @ T + dt - T)
        xyz_new = xyz @ A.transpose(0, 1) + b
        quat_new = quat_mul(rotmat_to_quat(A).unsqueeze(0), quat)
        return xyz_new, quat_new
