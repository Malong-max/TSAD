# -*- coding: utf-8 -*-
"""组合 patch：自适应阈值 + 细长结构感知定向分裂

把 adaptive_density（逐高斯梯度阈值）与 thin_split（细长高斯定向分裂）
合并为统一的 densify_and_split，解决两者各自 monkey-patch 同一方法
导致互相覆盖的冲突。

## 为什么必须合并而不是分别 install

两个模块都替换 GaussianModel.densify_and_split：thin_gs.install() 是
实例级赋值，adaptive_density.patch() 是类级赋值。无论谁后装，都会让
先装的那份改动**完全失效且不报错** —— 这是最危险的一类 bug：训练会
"成功"跑完 30000 迭代，但 ours 组与 base 组结果完全一样。

## 分工

  densify_and_clone        -> 只含 adaptive_density 的逐高斯阈值
                              （thin 模块本来就不碰 clone，无冲突）
  densify_and_split        -> 组合版，含全部四处改动
  update_learning_rate     -> 仅用于捕获真实迭代号（见下）

## 迭代号为什么必须挂钩

adaptive_density 用 STATE['iteration'] 判断方法是否生效（ad_start）。
官方 train.py 里 iteration 是 training() 的局部变量，外部拿不到。若不
挂钩，STATE['iteration'] 恒为 0，方法会静默不生效。train.py 每步都调
gaussians.update_learning_rate(iteration)，这是唯一能拿到真实迭代号、
又不需要改官方文件的位置。

## 消融开关（全部通过 cfg，不需要改代码）

  ad_gamma=0            关闭逐高斯阈值，退化为官方标量阈值
  thin_grad_scale=1.0   关闭细长降阈
  no_directional        关闭定向采样
  no_keep_short         关闭短轴尺度保留

四项全关时，本模块行为与官方 densify_and_split 逐行等价。
"""
import torch
import argparse

# 模块级状态。iteration 由 update_learning_rate 钩子写入，
# 这是方法能否生效的唯一开关来源，必须由训练循环真实驱动。
STATE = {'iteration': 0, 'ad_log': [], 'split_log': [], 'installed': False}


# ---------------------------------------------------------------- 断路器

def thin_gate(thin_all, ratio_all, frac_cap):
    """占比断路器：决定哪些细长高斯获得降阈。

    返回 (gate, n_gate)。gate 是 bool 张量，只有它为 True 的高斯才会被
    乘以 thin_grad_scale。

    为什么需要断路器：keep_short 让子高斯保持细长，细长又触发降阈，降阈
    带来更多分裂，分裂产生更多细长高斯 —— 正反馈。实测 bicycle 上
    thin_frac_all 从 iter 600 的 3.2% 单调涨到 iter 6500 的 33.9%，最终
    高斯数比基线多 34%。当 1/3 的高斯都算"细长"时，方法退化成"全局增加
    致密化预算"，掩膜内外提升几乎相同（+0.171 vs +0.180 dB），双重差分
    p=0.43 不显著，"针对细长结构"这个立论就站不住了。

    为什么用 top-k 而不是硬开关：硬开关（占比超限就全部停止降阈）会在
    阈值附近振荡，且丢弃了"哪些结构更该优先"的信息。top-k 按细长比降序
    取前 cap_n 个，天然优先保护栏杆、辐条这类真细长结构，而不是 ratio
    刚过线的边缘情况，行为单调不振荡。

    frac_cap <= 0 表示关闭断路器，直接返回 thin_all（用于消融对照）。
    """
    n = int(thin_all.shape[0])
    if frac_cap <= 0.0 or n == 0:
        return thin_all, int(thin_all.sum())

    cap_n = int(frac_cap * n)
    n_thin = int(thin_all.sum())
    # 未超限，或上限本身为 0（N 太小）：不裁剪
    if n_thin <= cap_n or cap_n <= 0:
        return thin_all, n_thin

    idx = torch.nonzero(thin_all, as_tuple=True)[0]
    order = idx[torch.argsort(ratio_all[idx], descending=True)][:cap_n]
    gate = torch.zeros_like(thin_all)
    gate[order] = True
    return gate, int(gate.sum())


def patch_combined(cfg):
    """安装组合 patch。

    必须在 gaussian-splatting 已进入 sys.path 之后调用（train_combined.py
    负责）。所有依赖官方仓库的 import 都放在函数内部，保证本模块在任何
    环境下都能被 import（便于离线单元测试）。

    返回 STATE（同一个模块级对象），供训练结束后 dump 日志。
    """
    from scene.gaussian_model import GaussianModel
    from utils.general_utils import build_rotation
    from thin_gs import thin_axis_stats, directional_std, split_scaling
    import adaptive_density as ad

    STATE['iteration'] = 0
    STATE['ad_log'] = []
    STATE['split_log'] = []

    o_clone = GaussianModel.densify_and_clone
    o_split = GaussianModel.densify_and_split
    o_ulr = GaussianModel.update_learning_rate

    ad_gamma = float(cfg['ad_gamma'])
    ad_start = int(cfg['ad_start'])
    thin_ratio = float(cfg['thin_ratio'])
    tgs = float(cfg['thin_grad_scale'])
    frac_cap = float(cfg.get('thin_frac_cap', 0.15))
    use_dir = bool(cfg['directional'])
    use_keep = bool(cfg['keep_short'])

    def _thr_vec(self, max_grad):
        """逐高斯阈值向量，形状 (N,)，与 padded_grad 对齐。

        ad_gamma=0 时返回 None，表示使用官方标量阈值（消融基准）。
        """
        if ad_gamma == 0.0:
            return None
        return ad.per_gaussian_threshold(
            self.get_scaling.detach(), max_grad, ad_gamma,
            ref_q=cfg['ad_ref_q'],
            clamp=(cfg['ad_clamp_lo'], cfg['ad_clamp_hi']),
            only_lower=not cfg['ad_two_sided']).squeeze(1)

    # --- 迭代号钩子：没有它方法会静默不生效 ---
    def update_learning_rate(self, iteration):
        STATE['iteration'] = iteration
        return o_ulr(self, iteration)

    # --- clone：只加逐高斯阈值 ---
    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        it = STATE['iteration']
        if it < ad_start:
            return o_clone(self, grads, grad_threshold, scene_extent)
        thr = _thr_vec(self, grad_threshold)
        if thr is None:
            return o_clone(self, grads, grad_threshold, scene_extent)
        n0 = self.get_xyz.shape[0]
        r = o_clone(self, grads, thr, scene_extent)
        if len(STATE['ad_log']) < 60:
            STATE['ad_log'].append(dict(
                iter=it, stage='clone', n_before=n0,
                n_after=self.get_xyz.shape[0],
                thr_median=float(thr.median()),
                thr_min=float(thr.min())))
        return r

    # --- split：逐高斯阈值 + 细长降阈 + 定向采样 + 尺度保留 ---
    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        it = STATE['iteration']
        if it < ad_start:
            return o_split(self, grads, grad_threshold, scene_extent, N)

        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device='cuda')
        padded_grad[:grads.shape[0]] = grads.squeeze()

        scaling_all = self.get_scaling
        long_idx_all, ratio_all = thin_axis_stats(scaling_all)
        # thin_all 是**形状事实**：哪些高斯当前是细长的。
        # 它用于定向分裂与尺度保留，不受断路器影响 —— 那是方法的核心贡献。
        thin_all = ratio_all > thin_ratio

        # 改动 1a：逐高斯自适应阈值（细高斯阈值更低，更容易分裂）
        thr = _thr_vec(self, grad_threshold)
        if thr is None:
            thr = torch.full_like(padded_grad, grad_threshold)

        # 改动 1b：细长高斯额外降阈，但受占比断路器约束（见 thin_gate）
        gate, n_gate = thin_gate(thin_all, ratio_all, frac_cap)

        if tgs != 1.0:
            thr = torch.where(gate, thr * tgs, thr)

        selected_pts_mask = padded_grad >= thr
        # 原版条件保留：只分裂已经"大到该拆"的高斯
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(scaling_all, dim=1).values >
            self.percent_dense * scene_extent)

        if selected_pts_mask.sum() == 0:
            return

        sel_scaling = scaling_all[selected_pts_mask]
        sel_long = long_idx_all[selected_pts_mask]
        sel_thin = thin_all[selected_pts_mask]

        # 改动 2：定向采样（细长高斯短轴 std 置零，子高斯沿杆排开）
        if use_dir:
            base_std = directional_std(sel_scaling, sel_long, sel_thin)
        else:
            base_std = sel_scaling
        stds = base_std.repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device='cuda')
        samples = torch.normal(mean=means, std=stds)

        rots = build_rotation(
            self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = (torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
                   + self.get_xyz[selected_pts_mask].repeat(N, 1))

        # 改动 3：尺度保留（细长高斯只缩长轴，短轴原样保留）
        if use_keep:
            new_s = split_scaling(sel_scaling, sel_long, sel_thin, N)
        else:
            new_s = sel_scaling / (0.8 * N)
        new_scaling = self.scaling_inverse_activation(new_s.repeat(N, 1))

        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(
            N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacity,
            new_scaling, new_rotation, new_tmp_radii)

        n_split = int(selected_pts_mask.sum())
        n_thin = int(sel_thin.sum())
        self.thin_stat = {
            'iter': it,
            'n_split': n_split,
            'n_thin_split': n_thin,
            'n_total': int(self.get_xyz.shape[0]),
            # 形状事实：当前有多少高斯是细长的（决定定向分裂的作用面）
            'thin_frac_all': float(thin_all.float().mean()),
            # 断路器实际放行降阈的数量。二者分离才能验证断路器是否生效：
            # 若 thin_frac_all 涨过 cap 而 n_gated 被压住，说明断路器在工作。
            'n_gated': n_gate,
            'gated_frac': (float(n_gate) / n_init_points)
            if n_init_points else 0.0,
            'breaker_active': bool(n_gate < int(thin_all.sum())),
            'thin_frac_split': float(n_thin) / max(1, n_split),
            'thr_median': float(thr.median()),
        }

        # 首次生效时打印一次，用于确认方法真的在跑（防静默失效）
        if not STATE['split_log']:
            # FIRST_FIRED 是纯 ASCII 哨兵，供自动化校验方法是否真的生效。
            # 不要用中文做匹配：中文 Windows 下子进程 stdout 常按 GBK 写盘，
            # 用 UTF-8 读回来会乱码，导致"方法已生效却被判为未生效"的误报。
            print('[thin_combined][FIRST_FIRED] iter={} n_split={} '
                  'n_thin={} thin_in_split={:.4f} thin_frac_all={:.6f} '
                  'thr_median={:.6f}'.format(
                      it, n_split, n_thin,
                      float(n_thin) / max(1, n_split),
                      self.thin_stat['thin_frac_all'],
                      self.thin_stat['thr_median']))
            print('[thin_combined] 首次生效 iter={} | 分裂 {} 个（其中细长 '
                  '{}，占 {:.1%}）| 全场景细长占比 {:.4f} | 阈值中位 {:.6f}'
                  .format(it, n_split, n_thin,
                          float(n_thin) / max(1, n_split),
                          self.thin_stat['thin_frac_all'],
                          self.thin_stat['thr_median']))

        # 不设条数上限。整个训练只有约 145 次致密化（iter 600..15000，
        # 每 100 步一次），全记下来体积也很小。
        # 旧实现限制 60 条，导致 iter 6500 之后（78% 的训练过程）完全无记录，
        # 而汇总脚本又把"日志最后一条"当成最终状态展示 —— 表里的
        # "细长占比 33.86%"其实是 iter=6500 的中途值，不是 30000 步的结果。
        STATE['split_log'].append(dict(self.thin_stat))
        STATE['n_split_events'] = len(STATE['split_log'])

        prune_filter = torch.cat((
            selected_pts_mask,
            torch.zeros(N * selected_pts_mask.sum(),
                        device='cuda', dtype=bool)))
        self.prune_points(prune_filter)

    GaussianModel.update_learning_rate = update_learning_rate
    GaussianModel.densify_and_clone = densify_and_clone
    GaussianModel.densify_and_split = densify_and_split
    STATE['installed'] = True
    # 记录实际生效的配置快照，供事后核对消融组是否装对了开关
    STATE['cfg'] = dict(cfg)

    # INSTALLED 是纯 ASCII 哨兵，供自动化校验（中文匹配会被控制台编码破坏）
    print('[thin_combined][INSTALLED] thin_ratio={} thin_grad_scale={} '
          'thin_frac_cap={} directional={} keep_short={} ad_gamma={} '
          'ad_ref_q={} ad_clamp=[{},{}] ad_two_sided={} ad_start={}'.format(
              thin_ratio, tgs, frac_cap, use_dir, use_keep, ad_gamma,
              cfg['ad_ref_q'], cfg['ad_clamp_lo'], cfg['ad_clamp_hi'],
              cfg['ad_two_sided'], ad_start))
    print('[thin_combined] 已安装: thin_ratio={} thin_grad_scale={} '
          'thin_frac_cap={} | directional={} keep_short={} | ad_gamma={} '
          'ad_ref_q={} ad_clamp=[{},{}] two_sided={} | 从第 {} 步生效'.format(
              thin_ratio, tgs, frac_cap, use_dir, use_keep, ad_gamma,
              cfg['ad_ref_q'], cfg['ad_clamp_lo'], cfg['ad_clamp_hi'],
              cfg['ad_two_sided'], ad_start))
    if frac_cap > 0.0:
        print('[thin_combined] 占比断路器已启用：细长高斯超过全部高斯的 '
              '{:.0%} 后，只给细长比最高的前 {:.0%} 降阈（按 top-k 选择），'
              '定向分裂与尺度保留不受影响'.format(frac_cap, frac_cap))
    else:
        print('[thin_combined] 占比断路器已关闭（thin_frac_cap=0），'
              '细长占比可能失控上涨')

    if ad_gamma == 0.0 and tgs == 1.0 and not use_dir and not use_keep:
        print('[thin_combined] 注意：四项开关全关，行为与官方 3DGS 完全一致')

    return STATE


def parse_combined_args():
    """从 sys.argv 摘取本方法专用参数，返回 (cfg, remaining_argv)。

    remaining_argv 原样交给官方 train.py 的解析器，保证 base 与 ours
    共用同一条命令行、同一份仓库，对比没有隐藏变量。
    """
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument('--ours_thin', action='store_true',
                        help='启用细长结构感知自适应致密化')

    # --- thin 模块（细长结构感知）---
    parser.add_argument('--thin_ratio', type=float, default=3.0,
                        help='s_max/s_mid 超过此值判为细长。用 s_mid 而非 '
                             's_min 才能区分杆状与片状')
    parser.add_argument('--thin_grad_scale', type=float, default=0.3,
                        help='细长高斯梯度阈值缩放，<1 更早分裂；'
                             '1.0=关闭该项')
    parser.add_argument('--thin_frac_cap', type=float, default=0.15,
                        help='占比断路器上限：细长高斯超过全部高斯的此比例后，'
                             '只给细长比最高的前 cap*N 个降阈（top-k 选择），'
                             '切断"降阈->更多分裂->更多细长->继续降阈"的正反馈。'
                             '实测不设上限时 bicycle 上占比会从 3%% 涨到 34%%，'
                             '方法退化成全局加容量、双重差分不显著。'
                             '设 0 关闭断路器（用于消融对照，复现失控行为）')
    parser.add_argument('--no_directional', action='store_true',
                        help='消融：关闭定向采样')
    parser.add_argument('--no_keep_short', action='store_true',
                        help='消融：关闭短轴尺度保留')

    # --- adaptive_density 模块（逐高斯阈值）---
    parser.add_argument('--ad_gamma', type=float, default=0.5,
                        help='逐高斯阈值指数；0=官方标量阈值（消融基准）')
    parser.add_argument('--ad_ref_q', type=float, default=0.25,
                        help='参考分位。勿用 0.5：中位数会让一半高斯阈值'
                             '升高，抑制本该发生的正常分裂')
    parser.add_argument('--ad_clamp_lo', type=float, default=0.2,
                        help='阈值倍率下限，防最细高斯无限分裂爆显存')
    parser.add_argument('--ad_clamp_hi', type=float, default=5.0,
                        help='阈值倍率上限')
    parser.add_argument('--ad_two_sided', action='store_true',
                        help='允许抬高粗高斯阈值（默认只降不升）')
    parser.add_argument('--ad_start', type=int, default=0,
                        help='生效起点迭代。默认 0 即可：3DGS 本身从 '
                             '500 步才开始致密化，此前钩子不会被触发')

    args, remaining = parser.parse_known_args()

    cfg = {
        'ours_thin': args.ours_thin,
        'thin_ratio': args.thin_ratio,
        'thin_grad_scale': args.thin_grad_scale,
        'thin_frac_cap': args.thin_frac_cap,
        'directional': not args.no_directional,
        'keep_short': not args.no_keep_short,
        'ad_gamma': args.ad_gamma,
        'ad_ref_q': args.ad_ref_q,
        'ad_clamp_lo': args.ad_clamp_lo,
        'ad_clamp_hi': args.ad_clamp_hi,
        'ad_two_sided': args.ad_two_sided,
        'ad_start': args.ad_start,
    }
    return cfg, remaining
