# -*- coding: utf-8 -*-
"""帧质量评分：清晰度、共视重叠率、相机运动量

这是"自适应关键帧选择"的第一步。对视频抽出的候选帧逐帧打分，
后续由 selector 结合几何覆盖做贪心选择。

三个准则：
  1. sharpness  —— 拉普拉斯方差 + 频域高频能量占比，衡量是否模糊
  2. overlap    —— 基于 COLMAP 共视 3D 点的帧间重叠率，衡量冗余
  3. motion     —— 相邻帧相机中心位移 + 光轴转角，衡量运动快慢
"""
import os
import numpy as np
import cv2


# ---------------- 1. 清晰度 ----------------

def sharpness_laplacian(gray):
    """拉普拉斯方差。值越大越清晰，对噪声较敏感。"""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sharpness_freq(gray, cutoff_ratio=0.25):
    """频域高频能量占比。相对光照和内容变化更稳健。

    对灰度图做 FFT，统计半径超过 cutoff_ratio * min(H,W)/2
    的频率分量能量占总能量的比例。模糊图像高频缺失，占比低。
    """
    h, w = gray.shape
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.abs(f)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_cut = cutoff_ratio * min(h, w) / 2.0
    total = mag.sum() + 1e-12
    return float(mag[r > r_cut].sum() / total)


def compute_sharpness(img_path, max_side=640):
    """读图并计算两种清晰度指标。缩放到 max_side 以加速。"""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f'cannot read {img_path}')
    h, w = img.shape
    s = max_side / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)),
                         interpolation=cv2.INTER_AREA)
    return {
        'lap_var': sharpness_laplacian(img),
        'hf_ratio': sharpness_freq(img),
    }


# ---------------- 2. 共视重叠率 ----------------

def covisibility_matrix(frames, min_points=1):
    """基于 COLMAP 共视 3D 点计算帧间重叠率矩阵

    overlap[i,j] = |P_i ∩ P_j| / min(|P_i|, |P_j|)
    用 min 而非 union 作分母：关心的是"j 的信息是否已被 i 覆盖"，
    这对判断冗余更直接。

    Returns:
        overlap: (N,N) float32，对角为 1
        sets:    List[set]，每帧的有效 3D 点 id 集合
    """
    sets = []
    for f in frames:
        ids = f.point3D_ids
        sets.append(set(int(x) for x in ids[ids > 0]))

    n = len(frames)
    overlap = np.eye(n, dtype=np.float32)
    for i in range(n):
        si = sets[i]
        if len(si) < min_points:
            continue
        for j in range(i + 1, n):
            sj = sets[j]
            if len(sj) < min_points:
                continue
            inter = len(si & sj)
            denom = min(len(si), len(sj))
            v = inter / denom if denom else 0.0
            overlap[i, j] = overlap[j, i] = v
    return overlap, sets


# ---------------- 3. 相机运动量 ----------------

def camera_motion(frames, scale=None):
    """逐帧相机运动量：与前一帧的位移和光轴转角

    Args:
        scale: 场景尺度，用于归一化位移；None 则用平均位移归一
    Returns:
        dict of arrays: trans（归一化位移）, rot_deg（转角，度）
    """
    n = len(frames)
    trans = np.zeros(n, dtype=np.float32)
    rot = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        d = np.linalg.norm(frames[i].center - frames[i - 1].center)
        trans[i] = d
        c = float(np.clip(np.dot(frames[i].forward,
                                 frames[i - 1].forward), -1.0, 1.0))
        rot[i] = np.degrees(np.arccos(c))
    trans[0] = trans[1] if n > 1 else 0.0
    rot[0] = rot[1] if n > 1 else 0.0

    denom = scale if scale else (trans.mean() + 1e-12)
    return {'trans': trans / denom, 'rot_deg': rot, 'trans_raw': trans}
