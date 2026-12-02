# -*- coding: utf-8 -*-
"""对一个场景跑完整分析：帧质量 + 各策略选择 + 覆盖度评估，结果存 npz/json"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_io import load_colmap_frames, scene_scale          # noqa: E402
from frame_metrics import (compute_sharpness, covisibility_matrix,  # noqa: E402
                           camera_motion)
from selector import (select_uniform, select_random,            # noqa: E402
                      select_sharpest_per_block,
                      select_coverage_greedy)
from coverage import evaluate_selection                         # noqa: E402


def analyze(scene_dir, out_dir, k_list=(15, 25, 40, 60), images_sub='images'):
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(scene_dir.rstrip('/\\'))
    print(f'[{name}] loading COLMAP ...')
    frames = load_colmap_frames(scene_dir)
    n = len(frames)
    scale = scene_scale(frames)
    print(f'[{name}] {n} frames, scale={scale:.3f}')

    # --- 1. 清晰度 ---
    t0 = time.time()
    lap, hf = np.zeros(n), np.zeros(n)
    img_dir = os.path.join(scene_dir, images_sub)
    for i, f in enumerate(frames):
        s = compute_sharpness(os.path.join(img_dir, f.name))
        lap[i], hf[i] = s['lap_var'], s['hf_ratio']
        if (i + 1) % 50 == 0:
            print(f'  sharpness {i+1}/{n}')
    print(f'[{name}] sharpness done in {time.time()-t0:.1f}s')

    # --- 2. 共视 & 运动 ---
    t0 = time.time()
    overlap, _ = covisibility_matrix(frames)
    motion = camera_motion(frames, scale)
    print(f'[{name}] covis+motion done in {time.time()-t0:.1f}s')

    # 综合质量分：清晰度两项归一化后取均值
    def nz(x):
        lo, hi = np.percentile(x, 5), np.percentile(x, 95)
        return np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)
    quality = 0.5 * nz(lap) + 0.5 * nz(hf)

    # --- 3. 各策略 + 评估 ---
    all_ids = set()
    for f in frames:
        ids = f.point3D_ids
        all_ids.update(int(x) for x in ids[ids > 0])

    records = []
    sel_store = {}
    for K in k_list:
        if K > n:
            continue
        cand = {
            'uniform': select_uniform(n, K),
            'random': select_random(n, K, seed=0),
            'sharpest': select_sharpest_per_block(quality, K),
            'ours': select_coverage_greedy(frames, K, quality=quality,
                                          overlap=overlap),
        }
        for m, idx in cand.items():
            ev = evaluate_selection(frames, idx, quality=quality,
                                    all_point_ids=all_ids)
            ev.update({'scene': name, 'method': m, 'K': K})
            records.append(ev)
            sel_store[f'{m}_{K}'] = np.asarray(idx, dtype=np.int32)
            print(f'  K={K:3d} {m:9s} ptcov={ev["point_coverage"]:.4f} '
                  f'angunif={ev["angular_uniformity"]:.4f} '
                  f'maxgap={ev["max_view_gap"]:.4f} q={ev["mean_quality"]:.3f}')

    # --- 4. 存盘 ---
    npz = os.path.join(out_dir, f'{name}_analysis.npz')
    np.savez_compressed(
        npz,
        names=np.array([f.name for f in frames]),
        centers=np.stack([f.center for f in frames]),
        forwards=np.stack([f.forward for f in frames]),
        lap_var=lap, hf_ratio=hf, quality=quality,
        overlap=overlap.astype(np.float16),
        trans=motion['trans'], rot_deg=motion['rot_deg'],
        scale=np.array([scale]), **sel_store)
    with open(os.path.join(out_dir, f'{name}_metrics.json'), 'w',
              encoding='utf-8') as fp:
        json.dump(records, fp, indent=2, ensure_ascii=False)
    print(f'[{name}] saved -> {npz}')
    return records


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--out', default='../results')
    ap.add_argument('--images', default='images')
    ap.add_argument('--k', default='15,25,40,60')
    a = ap.parse_args()
    analyze(a.scene, a.out, tuple(int(x) for x in a.k.split(',')),
            images_sub=a.images)
