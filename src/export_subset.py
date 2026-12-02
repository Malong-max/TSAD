# -*- coding: utf-8 -*-
"""把选出的关键帧子集导出为可直接训练的 COLMAP 数据集

核心问题：3DGS 的 readColmapSceneInfo 按 `idx % llffhold == 0` 从
**当前数据集内部**划测试集。若直接把 K 帧导出成新数据集，测试集会
随选帧策略变化，各策略的 PSNR 就失去可比性。

解决办法：固定测试集协议。
  1. 先在**完整**场景上按 idx % 8 == 0 划出测试帧，全程锁定；
  2. 关键帧只从剩余的训练候选帧里选；
  3. 导出时写 sparse/0/test.txt 并用 --llffhold 0 训练，
     让 3DGS 读取显式测试列表而非重新按间隔划分。

这样所有策略、所有 K 值共享同一测试集，PSNR 才可比。
"""
import os
import sys
import json
import shutil
import argparse
import struct

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_io import load_colmap_frames, load_intrinsics, load_points3D


LLFFHOLD = 8


def split_holdout(frames, llffhold=LLFFHOLD):
    """在完整场景上划分测试帧 / 训练候选帧

    与 3DGS 的规则严格一致：按图像名排序后取 idx % llffhold == 0。
    frames 已由 load_colmap_frames 按 name 排序。

    Returns:
        train_idx, test_idx: 在 frames 中的下标列表
    """
    test_idx = [i for i in range(len(frames)) if i % llffhold == 0]
    train_idx = [i for i in range(len(frames)) if i % llffhold != 0]
    return train_idx, test_idx


def write_images_txt(path, frames, sel_idx):
    """写 COLMAP images.txt（只含选中帧 + 测试帧）

    每帧两行：第一行位姿，第二行 2D 点。第二行留空即可，
    3DGS 的 read_extrinsics_text 会解析为空的 xys/point3D_ids，
    训练只用位姿，不用 2D 观测。
    """
    with open(path, 'w') as f:
        f.write('# Image list\n')
        f.write(f'# Number of images: {len(sel_idx)}\n')
        for new_id, i in enumerate(sel_idx, start=1):
            fr = frames[i]
            q = rotmat2qvec(fr.R)
            t = fr.t
            f.write(f'{new_id} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} '
                    f'{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} '
                    f'{fr.camera_id if hasattr(fr, "camera_id") else 1} '
                    f'{fr.name}\n')
            f.write('\n')


def rotmat2qvec(R):
    """旋转矩阵 -> 四元数 (w,x,y,z)，qvec2rotmat 的逆运算"""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    vals, vecs = np.linalg.eigh(K)
    qvec = vecs[[3, 0, 1, 2], np.argmax(vals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def write_cameras_txt(path, cams):
    """写 COLMAP cameras.txt，内参原样保留"""
    with open(path, 'w') as f:
        f.write('# Camera list\n')
        f.write(f'# Number of cameras: {len(cams)}\n')
        for cid, c in cams.items():
            params = ' '.join(f'{p:.9f}' for p in c.params)
            f.write(f'{cid} {c.model} {c.width} {c.height} {params}\n')


def link_or_copy(src, dst, mode='hardlink'):
    """建立图像引用。硬链接不占额外空间，失败则回退到复制。"""
    if os.path.exists(dst):
        return
    if mode == 'hardlink':
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def export(scene_dir, out_dir, sel_idx, test_idx, frames, cams,
           images_sub='images', link_mode='hardlink'):
    """导出一个训练就绪的子集数据集

    Args:
        sel_idx:  选中的训练帧下标（在 frames 中）
        test_idx: 固定测试帧下标，全程不变
    Returns:
        导出目录路径
    """
    sp = os.path.join(out_dir, 'sparse', '0')
    img_out = os.path.join(out_dir, images_sub)
    os.makedirs(sp, exist_ok=True)
    os.makedirs(img_out, exist_ok=True)

    # 训练帧 + 测试帧一起写入，靠 test.txt 区分角色
    all_idx = sorted(set(sel_idx) | set(test_idx))

    write_images_txt(os.path.join(sp, 'images.txt'), frames, all_idx)
    write_cameras_txt(os.path.join(sp, 'cameras.txt'), cams)

    # 显式测试集列表，配合 --llffhold 0 使用
    with open(os.path.join(sp, 'test.txt'), 'w') as f:
        for i in test_idx:
            f.write(frames[i].name + '\n')

    # 初始点云：直接复用完整场景的稀疏点云。
    # 这是有意的设计——保证所有策略的初始高斯完全相同，
    # 差异只来自"用哪些帧监督"，实验变量才干净。
    src_ply = os.path.join(scene_dir, 'sparse', '0', 'points3D.ply')
    dst_ply = os.path.join(sp, 'points3D.ply')
    if os.path.exists(src_ply):
        link_or_copy(src_ply, dst_ply, link_mode)
    else:
        xyz, rgb, _ = load_points3D(scene_dir)
        _store_ply(dst_ply, xyz, rgb)

    # 图像引用
    src_img_dir = os.path.join(scene_dir, images_sub)
    for i in all_idx:
        nm = frames[i].name
        link_or_copy(os.path.join(src_img_dir, nm),
                     os.path.join(img_out, nm), link_mode)

    meta = {'source': scene_dir.replace('\\', '/'),
            'n_train': len(sel_idx), 'n_test': len(test_idx),
            'train_names': [frames[i].name for i in sel_idx],
            'test_names': [frames[i].name for i in test_idx]}
    with open(os.path.join(out_dir, 'subset_meta.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return out_dir


def _store_ply(path, xyz, rgb):
    """最小实现的 ply 写出，避免依赖 3DGS 的 storePly"""
    from plyfile import PlyData, PlyElement
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    normals = np.zeros_like(xyz)
    elems = np.empty(xyz.shape[0], dtype=dtype)
    elems[:] = list(map(tuple, np.concatenate(
        [xyz, normals, rgb], axis=1)))
    PlyData([PlyElement.describe(elems, 'vertex')]).write(path)
