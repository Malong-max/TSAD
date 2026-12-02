"""替换版 densify_and_split：逐行对照原版，只改采样与尺度两处。

保持原版的全部其他行为（选点条件的 percent_dense 门限、
densification_postfix 的调用方式、末尾 prune 原高斯），
这样 base 与 ours 的差异被限制在两个可解释的点上，
消融表才说得清是哪一处带来的增益。
"""
import torch
from utils.general_utils import build_rotation

from thin_gs import thin_axis_stats, directional_std, split_scaling


def make_split(g):
    """生成绑定到实例 g 的 densify_and_split 替换函数"""

    def densify_and_split(grads, grad_threshold, scene_extent, N=2):
        cfg = g.thin_cfg
        n_init_points = g.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device='cuda')
        padded_grad[:grads.shape[0]] = grads.squeeze()

        scaling_all = g.get_scaling
        long_idx_all, ratio_all = thin_axis_stats(scaling_all)
        thin_all = ratio_all > cfg['thin_ratio']

        # 改动 2：细长高斯用更低的梯度阈值，更早获得分裂机会
        thr = torch.full_like(padded_grad, grad_threshold)
        thr = torch.where(thin_all, thr * cfg['thin_grad_scale'], thr)

        selected_pts_mask = padded_grad >= thr
        # 原版条件保留：只分裂已经"大到该拆"的高斯
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(scaling_all, dim=1).values >
            g.percent_dense * scene_extent)

        if selected_pts_mask.sum() == 0:
            return

        sel_scaling = scaling_all[selected_pts_mask]
        sel_long = long_idx_all[selected_pts_mask]
        sel_thin = thin_all[selected_pts_mask]

        # 改动 1a：定向采样，细长高斯的短轴 std 置零
        if cfg['directional']:
            base_std = directional_std(sel_scaling, sel_long, sel_thin)
        else:
            base_std = sel_scaling
        stds = base_std.repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device='cuda')
        samples = torch.normal(mean=means, std=stds)

        rots = build_rotation(g._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = (torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
                   + g.get_xyz[selected_pts_mask].repeat(N, 1))

        # 改动 1b：细长高斯只缩长轴，短轴保持原尺度
        if cfg['keep_short']:
            new_s = split_scaling(sel_scaling, sel_long, sel_thin, N)
        else:
            new_s = sel_scaling / (0.8 * N)
        new_scaling = g.scaling_inverse_activation(new_s.repeat(N, 1))

        new_rotation = g._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = g._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = g._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = g._opacity[selected_pts_mask].repeat(N, 1)
        new_tmp_radii = g.tmp_radii[selected_pts_mask].repeat(N)

        g.densification_postfix(new_xyz, new_features_dc, new_features_rest,
                                new_opacity, new_scaling, new_rotation,
                                new_tmp_radii)

        # 统计量，供训练日志观察细长高斯占比是否被方法抬起来
        g.thin_stat = {
            'n_split': int(selected_pts_mask.sum()),
            'n_thin_split': int(sel_thin.sum()),
            'thin_frac_all': float(thin_all.float().mean()),
        }

        prune_filter = torch.cat((
            selected_pts_mask,
            torch.zeros(N * selected_pts_mask.sum(),
                        device='cuda', dtype=bool)))
        g.prune_points(prune_filter)

    return densify_and_split
