# -*- coding: utf-8 -*-
"""数据集审计：训练前的完整性与一致性检查

在把数据交给训练之前，必须先确认每个场景都满足：
  1. 位姿数与图像文件数一致（COLMAP 可能有未注册帧）
  2. 相机内参模型受 3DGS 支持（仅 SIMPLE_PINHOLE / PINHOLE）
  3. 各分辨率级别的图像目录齐全
  4. 稀疏点云规模足够（决定初始高斯数量与显存占用）

输出一份 JSON 审计报告，作为后续构建训练清单的依据。
"""
import os
import sys
import json
import argparse

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_io import (load_colmap_frames, load_intrinsics,
                       load_points3D, scene_scale)

# 3DGS 的 readColmapCameras 只处理这两种内参模型
SUPPORTED_MODELS = ('SIMPLE_PINHOLE', 'PINHOLE')

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')


def list_images(d):
    """列出目录下的图像文件名（排序）"""
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.endswith(IMAGE_EXTS))


def audit_scene(scene_dir, name=None):
    """审计单个场景，返回结果 dict"""
    name = name or os.path.basename(scene_dir)
    rec = {'scene': name, 'path': scene_dir.replace('\\', '/'),
           'ok': True, 'issues': []}

    # --- 位姿 ---
    try:
        frames = load_colmap_frames(scene_dir)
    except Exception as e:
        rec['ok'] = False
        rec['issues'].append(f'读取位姿失败: {e}')
        return rec
    rec['n_poses'] = len(frames)
    rec['scene_scale'] = round(scene_scale(frames), 4)

    # --- 图像文件 ---
    img_dir = os.path.join(scene_dir, 'images')
    imgs = list_images(img_dir)
    rec['n_images'] = len(imgs)
    pose_names = set(f.name for f in frames)
    missing = pose_names - set(imgs)          # 有位姿但缺图
    unposed = set(imgs) - pose_names          # 有图但没位姿
    rec['n_missing_image'] = len(missing)
    rec['n_unposed_image'] = len(unposed)
    if missing:
        rec['ok'] = False
        rec['issues'].append(f'{len(missing)} 帧有位姿但缺图像文件')
    if unposed:
        rec['issues'].append(f'{len(unposed)} 帧图像未被 COLMAP 注册，训练时会被忽略')

    # --- 降采样目录 ---
    levels = {}
    for lv in (2, 4, 8):
        sub = os.path.join(scene_dir, f'images_{lv}')
        n = len(list_images(sub))
        if n:
            levels[lv] = n
    rec['downsampled'] = levels

    # --- 分辨率 ---
    if imgs:
        with Image.open(os.path.join(img_dir, imgs[0])) as im:
            rec['image_wh'] = list(im.size)

    # --- 内参 ---
    try:
        cams = load_intrinsics(scene_dir)
        models = sorted(set(c.model for c in cams.values()))
        rec['camera_models'] = models
        rec['n_cameras'] = len(cams)
        c0 = list(cams.values())[0]
        rec['colmap_wh'] = [int(c0.width), int(c0.height)]
        bad = [m for m in models if m not in SUPPORTED_MODELS]
        if bad:
            rec['ok'] = False
            rec['issues'].append(f'不支持的相机模型 {bad}，需先 undistort')
    except Exception as e:
        rec['issues'].append(f'读取内参失败: {e}')

    return rec


def audit_points(scene_dir, rec):
    """稀疏点云统计（较慢，单独一步）

    初始点数直接决定 3DGS 起始高斯数量，进而决定显存占用，
    是判断"哪些场景能在 24GB 上跑满 30k 迭代"的关键依据。
    """
    try:
        xyz, rgb, err = load_points3D(scene_dir)
    except Exception as e:
        rec['issues'].append(f'读取点云失败: {e}')
        return rec
    rec['n_points3D'] = int(len(xyz))
    rec['point_err_mean'] = round(float(np.mean(err)), 4)
    # 场景包围盒对角线长度，用于横向比较场景空间跨度
    span = xyz.max(axis=0) - xyz.min(axis=0)
    rec['bbox_diag'] = round(float(np.linalg.norm(span)), 3)
    return rec


def build_scene_list(data_root):
    """扫描 data 根目录，返回 [(相对名, 绝对路径)]

    认定标准：目录下同时存在 images/ 与 sparse/
    """
    out = []
    for group in sorted(os.listdir(data_root)):
        gdir = os.path.join(data_root, group)
        if not os.path.isdir(gdir):
            continue
        for scene in sorted(os.listdir(gdir)):
            sdir = os.path.join(gdir, scene)
            if (os.path.isdir(os.path.join(sdir, 'images')) and
                    os.path.isdir(os.path.join(sdir, 'sparse'))):
                out.append((f'{group}/{scene}', sdir))
    return out


def main():
    ap = argparse.ArgumentParser(description='3DGS 数据集审计')
    ap.add_argument('--data', default='data', help='数据根目录')
    ap.add_argument('--out', default='results/audit.json')
    ap.add_argument('--no-points', action='store_true',
                    help='跳过点云统计（更快）')
    args = ap.parse_args()

    scenes = build_scene_list(args.data)
    print(f'发现 {len(scenes)} 个场景\n')
    print(f'{"场景":<18}{"位姿":>6}{"图像":>6}{"未注册":>7}'
          f'{"点数":>10}{"尺度":>8}  状态')
    print('-' * 68)

    recs = []
    for name, sdir in scenes:
        rec = audit_scene(sdir, name)
        if not args.no_points and rec.get('n_poses'):
            rec = audit_points(sdir, rec)
        recs.append(rec)
        print(f'{name:<18}{rec.get("n_poses",0):>6}'
              f'{rec.get("n_images",0):>6}{rec.get("n_unposed_image",0):>7}'
              f'{rec.get("n_points3D",0):>10}'
              f'{rec.get("scene_scale",0):>8.2f}'
              f'  {"OK" if rec["ok"] else "FAIL"}')
        for msg in rec['issues']:
            print(f'{"":<18}  ! {msg}')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(recs, f, ensure_ascii=False, indent=2)

    n_ok = sum(1 for r in recs if r['ok'])
    tot_frames = sum(r.get('n_poses', 0) for r in recs)
    print(f'\n可用场景 {n_ok}/{len(recs)}，累计可训练帧 {tot_frames}')
    print(f'报告已写入 {args.out}')


if __name__ == '__main__':
    main()
