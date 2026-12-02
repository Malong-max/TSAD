# -*- coding: utf-8 -*-
"""关键帧选择器：基线策略 + 覆盖度驱动的贪心选择

基线（用于论文对照）：
  - uniform:  固定间隔抽帧，当前通行做法
  - random:   随机抽帧
  - sharpest: 分块取最清晰帧（只考虑质量，不考虑覆盖）

本方法（coverage-greedy）：
  在相机位姿的"视角空间"上做最远点采样（FPS），优先选择填补
  视角空洞的帧，再用帧质量分和共视冗余度做修正。
"""
import numpy as np


# ---------------- 基线策略 ----------------

def select_uniform(n_total, k):
    """固定间隔抽 k 帧"""
    if k >= n_total:
        return list(range(n_total))
    return np.linspace(0, n_total - 1, k).round().astype(int).tolist()


def select_random(n_total, k, seed=0):
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_total, size=min(k, n_total),
                             replace=False).tolist())


def select_sharpest_per_block(quality, k):
    """把序列均分成 k 块，每块取质量分最高的一帧"""
    n = len(quality)
    if k >= n:
        return list(range(n))
    bounds = np.linspace(0, n, k + 1).round().astype(int)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            out.append(a + int(np.argmax(quality[a:b])))
    return sorted(set(out))


# ---------------- 视角空间构造 ----------------

def viewpoint_features(frames, w_dir=1.0, w_pos=1.0):
    """把每帧映射到视角特征空间

    位置和朝向都影响"这一帧看到了什么"。位置按场景尺度归一化，
    朝向是单位向量，两者加权拼接成 6 维特征。
    在该空间做最远点采样，等价于让相机位置和视线方向都尽量分散。
    """
    centers = np.stack([f.center for f in frames]).astype(np.float64)
    dirs = np.stack([f.forward for f in frames]).astype(np.float64)
    centroid = centers.mean(axis=0)
    radius = np.linalg.norm(centers - centroid, axis=1).mean() + 1e-12
    pos = (centers - centroid) / radius
    return np.hstack([w_pos * pos, w_dir * dirs])


def farthest_point_sampling(feat, k, init_idx=0):
    """标准最远点采样，返回选中索引（按选中顺序）"""
    n = len(feat)
    if k >= n:
        return list(range(n))
    sel = [int(init_idx)]
    d = np.linalg.norm(feat - feat[init_idx], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(d))
        sel.append(nxt)
        d = np.minimum(d, np.linalg.norm(feat - feat[nxt], axis=1))
    return sel


# ---------------- 本方法 ----------------

def select_coverage_greedy(frames, k, quality=None, overlap=None,
                           w_dir=1.0, w_pos=1.0,
                           lambda_q=0.3, lambda_r=0.3):
    """覆盖度驱动的贪心选择

    每步的增益 = 视角覆盖增益 + lambda_q * 质量分 - lambda_r * 冗余惩罚

    - 覆盖增益：到已选帧集合的最小视角距离（FPS 思想）
    - 质量分：清晰度归一化到 [0,1]
    - 冗余惩罚：与已选帧的最大共视重叠率

    Args:
        quality: (N,) 归一化质量分，None 则不使用
        overlap: (N,N) 共视重叠率，None 则不使用
    Returns:
        选中的帧索引（升序）
    """
    n = len(frames)
    if k >= n:
        return list(range(n))

    feat = viewpoint_features(frames, w_dir=w_dir, w_pos=w_pos)
    q = np.zeros(n) if quality is None else _normalize(quality)

    # 起点：质量分最高的帧（避免从模糊帧起步）
    start = int(np.argmax(q)) if quality is not None else 0
    sel = [start]
    cov = np.linalg.norm(feat - feat[start], axis=1)
    cov /= (cov.max() + 1e-12)
    red = overlap[start].copy() if overlap is not None else np.zeros(n)

    for _ in range(k - 1):
        gain = cov + lambda_q * q - lambda_r * red
        gain[sel] = -np.inf
        nxt = int(np.argmax(gain))
        sel.append(nxt)
        d = np.linalg.norm(feat - feat[nxt], axis=1)
        d /= (d.max() + 1e-12)
        cov = np.minimum(cov, d)
        if overlap is not None:
            red = np.maximum(red, overlap[nxt])
    return sorted(sel)


def _normalize(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = np.percentile(x, 5), np.percentile(x, 95)
    return np.clip((x - lo) / (hi - lo + 1e-12), 0.0, 1.0)
