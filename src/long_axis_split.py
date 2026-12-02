# -*- coding: utf-8 -*-
"""对比基线 B1：Long-Axis Split (LAS) 的独立复现

## 这是什么

Deng et al., "Improving Densification in 3D Gaussian Splatting for
High-Fidelity Rendering", CVPR 2026 Findings（arXiv:2508.12313）提出的
Long-Axis Split 算子的复现，用作 TSAD 论文的**横向对比基线**。

它是目前已发表的致密化方法里与 TSAD 机制重叠度最高的一个：
两者都让子高斯沿父高斯的长轴排布、都只缩长轴。因此审稿人要求的
"与其他专门解决细长结构的已有方法做横向对比"，这一篇是绕不开的。

## 原文的 LAS 算子（逐条对应本文件实现）

设父高斯最长轴半长 L0，其余两轴半长 R0，子高斯中心到父中心的距离 d：

  1. 子高斯位置**固定**沿最长轴对称分布，以父中心为中点，d = 0.45 * L0
     （不是概率采样 —— 原文明确批评 split 的随机采样"限制了对形状的
      精细控制"）
  2. 子高斯最长轴半长 Ls = L0 - d
     （原文：使两个子高斯在父高斯的端点处与之相切）
  3. 子高斯其余两轴半长 Rs = R0 * sqrt(1 - d^2/L0^2)
     （原文式(9)，附录 A.4 给出几何证明：此取值使分裂前后
      "重叠面积与非重叠面积之差的绝对值"最小）
  4. 子高斯 opacity = 0.6 * 父 opacity
     （原文：单中心分布变双中心分布会带来密度分布差异，降低透明度可缓解；
      附录 A.7 显示 0.4~0.8 区间内质量变化不大，0.6 是经验最优）
  5. **LAS 完全取代 clone 和 split**，是唯一的致密化算子
     （原文："we only use Long-Axis Split as the densification operation"）
     其理由是：优化过程中高斯尺寸会自然收敛到平衡欠重建与过重建的值，
     因此不需要用尺寸来区分该 clone 还是该 split。

超参数 d=0.45、opacity 0.6 全部取自原文正文，非猜测。

## 与 TSAD 的机制差异（论文 related work 要用）

| 维度 | LAS (Deng et al.) | TSAD（本论文） |
|---|---|---|
| 是否识别细长高斯 | 否，对**所有**高斯无差别沿长轴分裂 | 是，r = s_max/(s_mid+eps) > 3.0 显式判据 |
| 梯度阈值调制 | 无 | 细长高斯阈值 × 0.3，更早分裂 |
| 短轴处理 | 缩至 sqrt(1-d^2/L0^2) ≈ 0.893 倍 | **完全保留**，防子高斯失去杆状截面 |
| 子高斯位置 | 确定性对称排布 | 沿长轴的高斯采样（短轴 std 置零） |
| 数量失控防护 | 原文靠 Growth Control（本复现未移植） | top-k 断路器 rho=0.15 |
| 动机 | 最小化分裂引入的几何扰动、加速收敛 | 细长杆状结构欠重建 |

最关键的区分：**LAS 不知道也不需要知道一个高斯是不是细长的**。
它对所有高斯一视同仁地沿长轴分裂，而 TSAD 只在判据命中时介入。
这也解释了为什么 LAS 的短轴要缩 —— 它不是为杆状结构设计的，
缩小短轴是它的几何最优解推导出来的通用结论。

## 移植范围与公平性声明（必须写进论文实验设置）

原文的完整方法包含 5 个组件：Edge-Aware Score (EAS)、LAS、
Recovery-Aware Pruning (RAP)、Multi-step Update (MU)、Growth Control (GC)。

**本文件只移植 LAS 一个算子**，其余四个不移植，原因是：

  - EAS 需要逐像素的边缘权重 × 渲染权重，要求改动光栅化器输出，
    且需要额外采样 Ns 个视图做前向渲染，不是致密化局部改动
  - RAP / MU 需要改训练主循环（按迭代号插入剪枝、改参数更新间隔）
  - GC 需要人为设定高斯预算上限，而我们的对比协议是"不限预算、
    跑满 30000 迭代"，加预算会引入与我们其他条件不一致的变量

同时，原文的另外两处实现细节也**不移植**，以保持与 A0 基线公平：
  - 原文调低了 position_lr_init=4e-5 / final=2e-6：我们沿用官方默认，
    否则 LAS 组与其他组的学习率不同，对比不公平
  - 原文移除了大高斯剪枝（big_points_ws）：我们**保留**官方的剪枝逻辑，
    否则 LAS 组会因少一道剪枝而白得好处

原文基于 TamingGS 代码库（带更快的 CUDA kernel）并施加高斯预算
（3M/1.5M/1M 分场景），因此**本复现的绝对数值不可与原文表格直接比对**。
本组的作用是"在同一条命令行、同一份官方仓库、同一分辨率协议下，
让 LAS 算子与 TSAD 正面对比"，这一点必须在论文里写明。

## 与官方代码的关系

不修改 gaussian-splatting 仓库的任何文件。运行时替换
GaussianModel.densify_and_prune（因为 LAS 取代 clone+split，
必须在调度层拦截，不能只替换 densify_and_split）。

## 显存警告

LAS 取代 clone+split 后，**所有**梯度达标的高斯都会被分裂（不再用尺寸
把小高斯分流到 clone），而原文靠 Growth Control 压制数量、我们没有移植。
因此 LAS 组的高斯数预期会明显高于 A0。已知 A5（4.77M 高斯）能在 12GB
上跑完，若 LAS 组增长超过此量级需降分辨率或加 --las_budget 约束。
先用 --plan 或小迭代数 smoke test 观察增长趋势。
"""
import math
import torch

# 模块级状态。与 thin_combined 同样的设计：iteration 由钩子写入。
STATE = {'iteration': 0, 'las_log': [], 'installed': False, 'cfg': None}


# ------------------------------------------------------------------
# 核心算子
# ------------------------------------------------------------------

def sorted_axes(scaling):
    """返回按降序排序的尺度与原始轴索引。

    s_sorted[:, 0] 是长轴（L0），[:, 1:] 是其余两轴（R0）。
    s_idx[:, 0] 是长轴在**原始 (x,y,z) 轴序**中的下标 —— 这一点很关键：
    build_rotation 返回的旋转矩阵列序是原始轴序，要沿长轴位移就必须
    用这个下标去取对应的列，不能默认第 0 列就是长轴。
    """
    s_sorted, s_idx = torch.sort(scaling, dim=1, descending=True)
    return s_sorted, s_idx


def las_child_geometry(scaling, d_frac):
    """计算 LAS 的子高斯尺度与位移距离（纯几何，不涉及坐标变换）。

    参数
      scaling : (M, 3) 父高斯在世界尺度下的三轴半长（已过 exp 激活）
      d_frac  : d = d_frac * L0，原文取 0.45

    返回 (child_scaling, d_offset)，均为 (M, 3)，按**降序轴序**排列：
      child_scaling[:, 0] = Ls = L0 - d
      child_scaling[:, 1:] = Rs = R0 * sqrt(1 - (d/L0)^2)
      d_offset[:, 0] = d，其余两轴为 0（子高斯只沿长轴偏移）

    数值保护
      L0 可能极小（训练早期或被剪枝边缘的高斯）。若 L0 -> 0，
      则 d/L0 -> 0/0。这里把比值裁剪到 [0, 1) 并对 L0 加极小量，
      避免 NaN 污染整轮训练。L0 极小时子高斯也极小，后续会被
      opacity 剪枝清掉，不影响结果。
    """
    L0 = scaling[:, 0:1].clamp_min(1e-10)
    R0 = scaling[:, 1:]

    d = d_frac * L0                                  # (M, 1)
    Ls = (L0 - d).clamp_min(1e-10)                   # 长轴缩短
    ratio_sq = (d / L0).clamp(0.0, 1.0 - 1e-6) ** 2   # (d/L0)^2
    Rs = R0 * torch.sqrt(1.0 - ratio_sq)             # 原文式(9)
    Rs = Rs.clamp_min(1e-10)

    child_scaling = torch.cat([Ls, Rs], dim=1)       # (M, 3) 降序轴序

    d_offset = torch.zeros_like(scaling)
    d_offset[:, 0:1] = d                             # 只沿长轴偏移
    return child_scaling, d_offset


def las_positions(xyz, rotation_quat, s_idx, d_offset):
    """生成两个子高斯的世界坐标：父中心 ± R·(排序后的位移向量)。

    参数
      xyz           : (M, 3) 父高斯中心
      rotation_quat : (M, 4) 父高斯四元数（原始存储，未归一化）
      s_idx         : (M, 3) sorted_axes 给出的降序轴索引
      d_offset      : (M, 3) las_child_geometry 给出的位移（降序轴序）

    为什么必须用 s_idx 重排旋转矩阵的列
      build_rotation(q) 返回的 R，其第 k 列是**原始第 k 轴**在世界坐标系
      的方向。而 d_offset 是按"长/中/短"降序排列的，第 0 个分量对应长轴。
      长轴在原始轴序里的下标是 s_idx[:, 0]，不一定是 0。
      因此要把 R 的列按 s_idx 重排，得到 R_sorted，其第 0 列才是长轴方向。
      漏掉这一步会让子高斯沿错误的轴排开 —— 而且不会报错，只会静默地
      让 LAS 退化成一个方向随机的算子，对比实验就作废了。

    返回 (new_xyz, new_rotation)，形状均为 (2M, ...)，
    前 M 行是 +d 侧子高斯，后 M 行是 -d 侧子高斯。
    """
    from utils.general_utils import build_rotation

    R = build_rotation(rotation_quat)                  # (M, 3, 3)
    # 按降序轴序重排列：R_sorted[..., j] = R[..., s_idx[..., j]]
    R_sorted = torch.gather(
        R, 2, s_idx.unsqueeze(1).expand(-1, 3, -1))    # (M, 3, 3)

    offset_world = torch.bmm(
        R_sorted, d_offset.unsqueeze(-1)).squeeze(-1)  # (M, 3)

    new_xyz = torch.cat([xyz + offset_world,
                         xyz - offset_world], dim=0)   # (2M, 3) 对称分布
    return new_xyz, R


def _las_prune(self, min_opacity, extent, max_screen_size):
    """官方 densify_and_prune 的剪枝尾段，逐行照抄，不做修改。

    做成模块级函数而不是闭包或实例方法，有两个原因：
      1. densify_and_prune 在"无候选"和"有候选"两条路径上都要调用它，
         两处必须完全一致，不能一份改了一份没改；
      2. 它不依赖 patch_las 的任何局部状态，本就应该是模块级的。
         早期版本把它写成 patch_las 内的闭包 def _las_prune(self,...)
         却用 self._las_prune(...) 调用 —— 闭包从未绑定到类上，运行时
         必然 AttributeError。提成模块级后调用方式为 _las_prune(self,...)。
    """
    prune_mask = (self.get_opacity < min_opacity).squeeze()
    if max_screen_size:
        big_points_vs = self.max_radii2D > max_screen_size
        big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
        prune_mask = torch.logical_or(
            torch.logical_or(prune_mask, big_points_vs), big_points_ws)
    self.prune_points(prune_mask)
    tmp_radii = self.tmp_radii
    self.tmp_radii = None
    torch.cuda.empty_cache()


def patch_las(cfg):
    """安装 LAS patch。

    必须在 gaussian-splatting 已进入 sys.path 之后调用（train_las.py 负责）。
    所有依赖官方仓库的 import 都放在函数内部，保证本模块在任何环境下
    都能被 import（便于离线单元测试与几何自检）。

    返回 STATE（同一个模块级对象），供训练结束后 dump 日志。
    """
    from scene.gaussian_model import GaussianModel

    STATE['iteration'] = 0
    STATE['las_log'] = []
    STATE['cfg'] = dict(cfg)

    d_frac = float(cfg['las_d_frac'])
    opac_frac = float(cfg['las_opacity_frac'])
    budget = int(cfg.get('las_budget') or 0)

    o_prune = GaussianModel.densify_and_prune
    o_ulr = GaussianModel.update_learning_rate

    # --- 迭代号钩子：与 thin_combined 同样的理由，没有它拿不到真实迭代号 ---
    def update_learning_rate(self, iteration):
        STATE['iteration'] = iteration
        return o_ulr(self, iteration)

    def densify_and_prune(self, max_grad, min_opacity, extent,
                          max_screen_size, radii):
        """LAS 取代 clone+split，剪枝逻辑保持官方原样。

        剪枝部分**逐行照抄官方实现**，不做任何修改，也不移除大高斯剪枝 ——
        原文移除了它，但那样 LAS 组会白得一道好处，与 A0 不公平。
        """
        it = STATE['iteration']

        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.tmp_radii = radii

        n0 = self.get_xyz.shape[0]

        # ---- LAS 候选选择 ----
        # 原文的 LAS 取代 clone+split，因此**不**用尺寸把高斯分流：
        # 只要梯度达标就分裂。这是 LAS 与官方 split 的关键差别之一，
        # 也是它高斯数增长更快的原因（原文靠 Growth Control 压制）。
        padded_grad = torch.zeros((n0,), device='cuda')
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected = padded_grad >= max_grad

        # 可选预算约束（默认关闭）。仅在 LAS 组高斯数失控到显存放不下时
        # 才启用，启用后必须在论文里明确声明，因为它偏离了原文协议。
        if budget > 0 and n0 >= budget:
            selected = torch.zeros_like(selected)

        n_sel = int(selected.sum())

        if n_sel == 0:
            # 没有候选也要走完剪枝，否则与官方行为不一致
            _las_prune(self, min_opacity, extent, max_screen_size)
            return

        # ---- 几何计算 ----
        scaling = self.get_scaling.detach()            # (N, 3) 世界尺度
        s_sorted, s_idx = sorted_axes(scaling)

        sel_scaling = s_sorted[selected]               # (M, 3) 降序
        sel_idx = s_idx[selected]                      # (M, 3)
        sel_xyz = self.get_xyz[selected]
        sel_quat = self._rotation[selected]

        child_scaling, d_offset = las_child_geometry(sel_scaling, d_frac)

        # child_scaling 是降序轴序，要还原回原始 (x,y,z) 轴序才能存进
        # _scaling。scatter 的逆操作：out[:, sel_idx[:, j]] = child[:, j]
        child_orig_order = torch.zeros_like(child_scaling)
        child_orig_order.scatter_(1, sel_idx, child_scaling)

        new_xyz, _ = las_positions(sel_xyz, sel_quat, sel_idx, d_offset)

        # ---- 属性继承 ----
        # 子高斯继承父的颜色与旋转；尺度按 LAS 公式；opacity 乘 0.6。
        rep = lambda t: torch.cat([t, t], dim=0)       # (M,...) -> (2M,...)

        new_scaling = self.scaling_inverse_activation(
            rep(child_orig_order))

        # opacity 数值保护（关键）
        # 官方 inverse_sigmoid 是裸的 log(x/(1-x))，没有任何裁剪。
        # 父 opacity 极小时 0.6*opac -> 0，log(0/(1-0)) = -inf；
        # 父 opacity 极大时虽不会越界（0.6*opac < 1 恒成立），
        # 但 -inf 会顺着优化器污染整轮训练。这里裁剪到 (eps, 1-eps)。
        parent_opac = self.get_opacity[selected]
        child_opac = (opac_frac * parent_opac).clamp(1e-7, 1.0 - 1e-7)
        new_opacity = self.inverse_opacity_activation(rep(child_opac))
        # NaN/inf 兜底：即便上面裁剪过，也再检一次，绝不能让脏值进优化器
        if not torch.isfinite(new_opacity).all():
            bad = ~torch.isfinite(new_opacity).squeeze(-1)
            new_opacity = torch.where(
                torch.isfinite(new_opacity), new_opacity,
                self.inverse_opacity_activation(
                    torch.full_like(child_opac, 0.01)))
            print('[las][WARN] opacity 出现非有限值 {} 个，已回退为 0.01'
                  .format(int(bad.sum())))

        new_rotation = rep(sel_quat)
        new_features_dc = rep(self._features_dc[selected])
        new_features_rest = rep(self._features_rest[selected])
        new_tmp_radii = rep(self.tmp_radii[selected])

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacity,
            new_scaling, new_rotation, new_tmp_radii)

        # ---- 删除父高斯 ----
        prune_filter = torch.cat((
            selected,
            torch.zeros(2 * n_sel, device='cuda', dtype=bool)))
        self.prune_points(prune_filter)

        n1 = self.get_xyz.shape[0]

        # ---- 记录 ----
        # L0/R0 的统计用于事后核对 LAS 是否真的在改变几何，
        # 以及子高斯是否退化（Rs 过小会导致针状化，正是 TSAD 要避免的）
        stat = dict(
            iter=it,
            n_before=n0,
            n_after=n1,
            n_split=n_sel,
            growth=(n1 - n0) / max(1, n0),
            L0_median=float(sel_scaling[:, 0].median()),
            R0_median=float(sel_scaling[:, 1].median()),
            Rs_median=float(child_scaling[:, 1].median()),
            # Rs/R0 实测比值，理论上 d=0.45 时应为 sqrt(1-0.45^2)=0.8930
            Rs_over_R0=float(
                (child_scaling[:, 1] /
                 sel_scaling[:, 1].clamp_min(1e-10)).median()),
        )
        STATE['las_log'].append(stat)

        # FIRST_FIRED 是纯 ASCII 哨兵，供自动化校验方法是否真的生效。
        # 不要用中文做匹配：中文 Windows 下子进程 stdout 常按 GBK 写盘，
        # 用 UTF-8 读回来会乱码，导致"已生效却被判为未生效"的误报。
        if len(STATE['las_log']) == 1:
            print('[las][FIRST_FIRED] iter={} n_split={} n_before={} '
                  'n_after={} L0_med={:.6f} Rs/R0={:.4f}'.format(
                      it, n_sel, n0, n1, stat['L0_median'],
                      stat['Rs_over_R0']))

        _las_prune(self, min_opacity, extent, max_screen_size)

    GaussianModel.update_learning_rate = update_learning_rate
    GaussianModel.densify_and_prune = densify_and_prune
    # clone 与 split 被 LAS 完全取代。这里**不**替换它们，而是替换调度层
    # densify_and_prune，因此官方的 clone/split 根本不会被调用。
    # 保留原方法不动的好处：万一本 patch 有 bug，卸载后行为完全可复原。
    STATE['installed'] = True

    print('[las][INSTALLED] d_frac={} opacity_frac={} budget={}'.format(
        d_frac, opac_frac, budget or 'off'))
    print('[las] LAS 已安装：取代 clone+split，剪枝保持官方原样')
    print('[las] 理论校验值：d={:.2f}*L0 时 Rs/R0 应为 sqrt(1-{:.2f}^2)'
          '={:.4f}'.format(d_frac, d_frac, math.sqrt(1 - d_frac ** 2)))
    return STATE


def parse_las_args():
    """从 sys.argv 摘取 LAS 专用参数，返回 (cfg, remaining_argv)。

    remaining_argv 原样交给官方 train.py 的解析器，保证 base / TSAD / LAS
    三组共用同一条命令行、同一份仓库，对比没有隐藏变量。
    """
    import argparse
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument('--ours_las', action='store_true',
                        help='启用 Long-Axis Split 对比基线（Deng et al. '
                             'CVPR 2026 Findings 的复现）')
    parser.add_argument('--las_d_frac', type=float, default=0.45,
                        help='子高斯中心到父中心的距离占长轴半长的比例。'
                             '原文取 0.45（附录 A.8 消融：再小会因重叠'
                             '增加而降低质量与帧率）')
    parser.add_argument('--las_opacity_frac', type=float, default=0.6,
                        help='子高斯 opacity 相对父高斯的比例。'
                             '原文取 0.6（附录 A.7 消融：0.4~0.8 区间'
                             '质量变化不大）')
    parser.add_argument('--las_budget', type=int, default=0,
                        help='高斯数上限，0=不限（原文协议）。'
                             '仅在 12GB 显存放不下时才启用，启用后'
                             '必须在论文里声明偏离了原文协议')

    args, remaining = parser.parse_known_args()
    cfg = {
        'ours_las': args.ours_las,
        'las_d_frac': args.las_d_frac,
        'las_opacity_frac': args.las_opacity_frac,
        'las_budget': args.las_budget,
    }
    return cfg, remaining