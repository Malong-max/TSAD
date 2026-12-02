# -*- coding: utf-8 -*-
"""COLMAP 位姿读取与相机几何工具

从 COLMAP sparse 模型中提取每帧的相机位姿（旋转 + 平移），
并转换为便于做视角覆盖分析的形式：相机中心、朝向单位向量。
"""
import os
import sys
import numpy as np

# 复用 3DGS 官方的 COLMAP 读取器。
# 注意：不能 `from scene.colmap_loader import ...`，因为 scene/__init__.py
# 会连带导入 gaussian_model -> simple_knn._C（CUDA 扩展）。
# 这里按文件路径单独加载该模块，避免依赖已编译的 CUDA 扩展。
import importlib.util as _ilu

_GS_ROOT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'gaussian-splatting')
_LOADER_PY = os.path.join(_GS_ROOT, 'scene', 'colmap_loader.py')

_spec = _ilu.spec_from_file_location('_gs_colmap_loader', _LOADER_PY)
_cl = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cl)

read_extrinsics_binary = _cl.read_extrinsics_binary
read_intrinsics_binary = _cl.read_intrinsics_binary
read_extrinsics_text = _cl.read_extrinsics_text
read_intrinsics_text = _cl.read_intrinsics_text
read_points3D_binary = _cl.read_points3D_binary
read_points3D_text = _cl.read_points3D_text
qvec2rotmat = _cl.qvec2rotmat


class FrameInfo:
    """单帧的位姿与元信息"""

    __slots__ = ['idx', 'name', 'R', 't', 'center', 'forward', 'point3D_ids',
                 'camera_id']

    def __init__(self, idx, name, R, t, point3D_ids=None, camera_id=1):
        self.idx = idx            # COLMAP image_id
        self.name = name          # 图像文件名
        self.camera_id = camera_id  # 关联的内参 id（导出子集时需要）
        self.R = R                # 世界->相机 旋转 (3,3)
        self.t = t                # 世界->相机 平移 (3,)
        # 相机中心（世界坐标）: C = -R^T * t
        self.center = -R.T @ t
        # 光轴朝向（世界坐标）: 相机 +z 在世界系的方向
        self.forward = R.T @ np.array([0.0, 0.0, 1.0])
        self.point3D_ids = point3D_ids

    def __repr__(self):
        return f'<Frame {self.name} c=({self.center[0]:.2f},' \
               f'{self.center[1]:.2f},{self.center[2]:.2f})>'


def load_colmap_frames(scene_dir, sparse_sub='sparse/0'):
    """读取 COLMAP 模型，返回按文件名排序的 FrameInfo 列表

    Args:
        scene_dir: 场景根目录（含 images/ 与 sparse/）
        sparse_sub: sparse 模型子路径
    Returns:
        frames: List[FrameInfo]，按图像名自然排序
    """
    sp = os.path.join(scene_dir, sparse_sub)
    try:
        extr = read_extrinsics_binary(os.path.join(sp, 'images.bin'))
    except (FileNotFoundError, OSError):
        extr = read_extrinsics_text(os.path.join(sp, 'images.txt'))

    frames = []
    for image_id, img in extr.items():
        R = qvec2rotmat(img.qvec)
        frames.append(FrameInfo(image_id, img.name, R,
                                np.array(img.tvec, dtype=np.float64),
                                point3D_ids=img.point3D_ids,
                                camera_id=int(img.camera_id)))
    frames.sort(key=lambda f: f.name)
    return frames


def load_intrinsics(scene_dir, sparse_sub='sparse/0'):
    """读取相机内参，返回 dict"""
    sp = os.path.join(scene_dir, sparse_sub)
    try:
        intr = read_intrinsics_binary(os.path.join(sp, 'cameras.bin'))
    except (FileNotFoundError, OSError):
        intr = read_intrinsics_text(os.path.join(sp, 'cameras.txt'))
    return intr


def load_points3D(scene_dir, sparse_sub='sparse/0'):
    """读取稀疏点云，返回 (xyz, rgb, errors)"""
    sp = os.path.join(scene_dir, sparse_sub)
    try:
        return read_points3D_binary(os.path.join(sp, 'points3D.bin'))
    except (FileNotFoundError, OSError):
        return read_points3D_text(os.path.join(sp, 'points3D.txt'))


def scene_scale(frames):
    """估计场景尺度：相机中心到质心的平均距离，用于归一化"""
    centers = np.stack([f.center for f in frames])
    centroid = centers.mean(axis=0)
    return float(np.linalg.norm(centers - centroid, axis=1).mean())
