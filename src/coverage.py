# -*- coding: utf-8 -*-
"""视角覆盖度评估

论文里需要一组"不依赖训练"的指标，来直接说明选出的帧子集在
视角分布上更均匀、覆盖更全。这样即使不跑完所有训练，也能先
证明选择策略本身的优越性。

三个指标：
  1. angular_uniformity  —— 相机方向在球面上的分布均匀度
  2. point_coverage      —— 选中帧共视的 3D 点占全集比例
  3. max_gap             —— 视角空间中最大空洞（未被覆盖的最远距离）
"""
import numpy as np
from selector import viewpoint_features


def point_coverage(frames, sel_idx, all_point_ids=None):
    """选中帧覆盖的稀疏点占全部点的比例

    直接反映"这批帧是否看遍了整个场景"。
    """
    if all_point_ids is None:
        all_ids = set()
        for f in frames:
            ids = f.point3D_ids
            all_ids.update(int(x) for x in ids[ids > 0])
    else:
        all_ids = all_point_ids

    sel_ids = set()
    for i in sel_idx:
        ids = frames[i].point3D_ids
        sel_ids.update(int(x) for x in ids[ids > 0])
    if not all_ids:
        return 0.0
    return len(sel_ids & all_ids) / len(all_ids)


def angular_uniformity(frames, sel_idx, n_bins=32):
    """相机朝向分布均匀度

    把选中帧的光轴方向投到单位球，做等面积分箱后算归一化熵。
    1.0 表示完全均匀，0 表示全挤在一个方向。
    """
    dirs = np.stack([frames[i].forward for i in sel_idx])
    # 等面积分箱：对 z 均匀分箱，对方位角均匀分箱
    z = np.clip(dirs[:, 2], -1.0, 1.0)
    az = np.arctan2(dirs[:, 1], dirs[:, 0])
    nz = max(2, int(np.sqrt(n_bins)))
    na = max(2, n_bins // nz)
    zi = np.clip(((z + 1) / 2 * nz).astype(int), 0, nz - 1)
    ai = np.clip(((az + np.pi) / (2 * np.pi) * na).astype(int), 0, na - 1)
    flat = zi * na + ai
    cnt = np.bincount(flat, minlength=nz * na).astype(np.float64)
    p = cnt[cnt > 0] / cnt.sum()
    ent = -(p * np.log(p)).sum()
    return float(ent / np.log(nz * na))


def max_view_gap(frames, sel_idx, w_dir=1.0, w_pos=1.0):
    """视角空间中的最大覆盖空洞

    对每个未选帧，算它到最近选中帧的视角距离，取最大值。
    值越小说明没有视角被漏掉。已按场景尺度归一化。
    """
    feat = viewpoint_features(frames, w_dir=w_dir, w_pos=w_pos)
    sel = np.asarray(sorted(set(sel_idx)), dtype=int)
    mask = np.ones(len(frames), dtype=bool)
    mask[sel] = False
    if not mask.any():
        return 0.0
    d = np.linalg.norm(feat[mask][:, None, :] - feat[sel][None, :, :], axis=2)
    return float(d.min(axis=1).max())


def mean_view_gap(frames, sel_idx, w_dir=1.0, w_pos=1.0):
    """平均覆盖空洞，配合 max_gap 一起看"""
    feat = viewpoint_features(frames, w_dir=w_dir, w_pos=w_pos)
    sel = np.asarray(sorted(set(sel_idx)), dtype=int)
    mask = np.ones(len(frames), dtype=bool)
    mask[sel] = False
    if not mask.any():
        return 0.0
    d = np.linalg.norm(feat[mask][:, None, :] - feat[sel][None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def evaluate_selection(frames, sel_idx, quality=None, all_point_ids=None):
    """汇总评估一个选择结果，返回指标 dict"""
    out = {
        'n_selected': len(sel_idx),
        'point_coverage': point_coverage(frames, sel_idx, all_point_ids),
        'angular_uniformity': angular_uniformity(frames, sel_idx),
        'max_view_gap': max_view_gap(frames, sel_idx),
        'mean_view_gap': mean_view_gap(frames, sel_idx),
    }
    if quality is not None:
        q = np.asarray(quality)
        out['mean_quality'] = float(q[sel_idx].mean())
    return out
