"""细结构自适应致密化：让位姿有误差时该分裂的细结构仍然分裂。

## 要解决的问题（已实测）

grad_bins.py：位姿残余 0.1164 度下，按 GT 梯度四分档的 PSNR 差是
1.231 / 2.048 / 3.318 / 4.271，比值 3.47 —— 损失集中在细结构。
gauss_stats.py：高斯**形状**与干净模型几乎相同（几何均值 −1.88%），是位置错了。

官方致密化对全场景用**同一个**梯度阈值 densify_grad_threshold=0.0002。位姿有
误差时，细结构处每个视角把高斯往不同方向推，累加的屏幕空间梯度**相互抵消**
而变小 —— 于是该分裂的地方反而达不到阈值，不分裂。高斯不够密，只能用少数
高斯去覆盖多个视角下位置不一致的细节，结果就是糊。

## 做法

把标量阈值换成**逐高斯**阈值：结构越细的地方阈值越低，越容易分裂。

    thr_i = max_grad * (s_i / s_ref) ^ gamma,  gamma > 0

s_i 取该高斯的最小轴（细结构处的高斯本身就薄），s_ref 取当前全场景最小轴的
中位数。细高斯 s_i < s_ref 得到更低的阈值，粗高斯阈值升高（顺带抑制天空、
墙面这类地方的无效分裂，把预算让给细结构）。

指数形式而非线性：尺度跨几个数量级，线性会让最细的那批阈值直接归零、无限分裂。
gamma 控制强度，gamma=0 完全退化为官方行为，便于消融。

## 为什么方向与前两次失败相反

pose_wf.py（21.591）和 pose_aware 机制 A（21.543）都在**削弱**监督：压高频、
抬尺度下限。两次都是三指标同向变差，说明这个设定下削弱信号换不来鲁棒性。
本方法是**增加模型容量**——在细结构处给更多高斯，而不是给更粗的高斯。

## 挂钩方式

官方 densify_and_clone/split 第 414/437 行是 `grads >= grad_threshold` 的逐元素
比较，传入逐高斯张量时广播天然成立，**不需要改官方代码**。只在 densify_and_prune
入口把标量换成张量。
"""
import torch


def per_gaussian_threshold(scaling, max_grad, gamma, ref_q=0.5,
                           clamp=(0.2, 5.0), only_lower=True):
    """逐高斯的致密化梯度阈值。

    scaling: (N,3) 世界尺度（get_scaling 的输出，已 exp）。
    返回 (N,1)，与 grads 的形状对齐以便广播。

    ref_q: 参考分位。**不用中位数**：中位数按定义让一半高斯阈值降、一半升，
    gamma 只控强度不控范围，而粗高斯阈值升高会抑制本该发生的正常分裂 ——
    那正是 pose_wf(21.591) 和 pa_floor(21.543) 两次失败的"削弱监督"模式。
    取 ref_q=0.25 则只有最细的 25% 拿到更低阈值。

    only_lower: 只降不升。粗高斯保持官方阈值，纯增量修改，保证最坏情况下
    退化为官方行为而不是比官方更糟。这是本方法与前两次尝试的关键区别。

    clamp 限制倍率范围：不设下限时最细的高斯可能每次致密化都分裂（爆显存）。
    """
    s = scaling.min(dim=1).values
    ref = torch.quantile(s, ref_q).clamp_min(1e-12)
    r = (s / ref).clamp_min(1e-6) ** gamma
    if only_lower:
        r = r.clamp_max(1.0)
    r = r.clamp(clamp[0], clamp[1])
    return (max_grad * r).unsqueeze(1)


def patch(cfg, STATE):
    """分别替换 densify_and_clone 和 densify_and_split。

    为什么不拦 densify_and_prune（第一版这么做，报 IndexError）：
    1. clone 里的比较是 `torch.norm(grads, dim=-1) >= thr`，左边是 (N,)，
       传 (N,1) 会广播成 (N,N) 的 mask —— 就是那个 IndexError。
    2. 更隐蔽的问题：clone **会增加高斯数量**，紧接着的 split 里
       `padded_grad` 已补零到新长度，而在 prune 层算好的阈值张量还是旧长度。
       即使形状侥幸能广播，也会把阈值对到错误的高斯上，静默出错。

    所以在每个函数入口各自现算阈值，长度天然正确，都返回 (N,)。
    """
    from scene.gaussian_model import GaussianModel
    o_clone = GaussianModel.densify_and_clone
    o_split = GaussianModel.densify_and_split
    STATE['ad_log'] = []

    def thr_of(self, max_grad):
        if not torch.is_tensor(max_grad):
            t = per_gaussian_threshold(
                self.get_scaling.detach(), max_grad, cfg.ad_gamma,
                ref_q=cfg.ad_ref_q, clamp=(cfg.ad_clamp_lo, cfg.ad_clamp_hi),
                only_lower=not cfg.ad_two_sided)
            return t.squeeze(1)
        return max_grad

    def active(it):
        return it >= cfg.ad_start and cfg.ad_gamma != 0.0

    def clone(self, grads, grad_threshold, scene_extent):
        it = STATE.get('iteration', 0)
        if not active(it):
            return o_clone(self, grads, grad_threshold, scene_extent)
        thr = thr_of(self, grad_threshold)
        n0 = self.get_xyz.shape[0]
        r = o_clone(self, grads, thr, scene_extent)
        if len(STATE['ad_log']) < 60:
            STATE['ad_log'].append(dict(
                iter=it, stage='clone', n_before=n0,
                n_after=self.get_xyz.shape[0],
                thr_median=float(thr.median()), thr_min=float(thr.min())))
        return r

    def split(self, grads, grad_threshold, scene_extent, N=2):
        it = STATE.get('iteration', 0)
        if not active(it):
            return o_split(self, grads, grad_threshold, scene_extent, N)
        thr = thr_of(self, grad_threshold)
        n0 = self.get_xyz.shape[0]
        r = o_split(self, grads, thr, scene_extent, N)
        if len(STATE['ad_log']) < 60:
            STATE['ad_log'].append(dict(
                iter=it, stage='split', n_before=n0,
                n_after=self.get_xyz.shape[0],
                thr_median=float(thr.median()), thr_min=float(thr.min())))
        return r

    GaussianModel.densify_and_clone = clone
    GaussianModel.densify_and_split = split
    print('[adaptive_density] 已启用：gamma={} 参考分位={} 倍率区间 [{}, {}] '
          '从第 {} 步生效'.format(cfg.ad_gamma, cfg.ad_ref_q, cfg.ad_clamp_lo,
                                  cfg.ad_clamp_hi, cfg.ad_start))
