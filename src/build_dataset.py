# -*- coding: utf-8 -*-
"""批量构建训练清单：为每个场景、每个策略、每个 K 值导出子集

产出目录结构（供 24GB 服务器直接跑）：
  prepared/
    truck/
      full/                     完整训练集（上界参照）
      uniform_k15/  ours_k15/ ...
      ...
    manifest.json               所有子集的清单 + 训练命令
"""
import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_io import load_colmap_frames, load_intrinsics, scene_scale
from frame_metrics import compute_sharpness, covisibility_matrix
from selector import (select_uniform, select_random,
                      select_sharpest_per_block, select_coverage_greedy)
from export_subset import split_holdout, export, LLFFHOLD

METHODS = ('uniform', 'random', 'sharpest', 'ours')


def _nz(x):
    """稳健归一化到 [0,1]，抗离群值"""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = np.percentile(x, 5), np.percentile(x, 95)
    return np.clip((x - lo) / (hi - lo + 1e-12), 0.0, 1.0)


def compute_quality(scene_dir, frames, images_sub='images', cache=None):
    """逐帧清晰度 -> 综合质量分，带磁盘缓存（这一步最慢）"""
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        if len(d['lap_var']) == len(frames):
            return d['lap_var'], d['hf_ratio']
    lap, hf = [], []
    img_dir = os.path.join(scene_dir, images_sub)
    for i, fr in enumerate(frames):
        m = compute_sharpness(os.path.join(img_dir, fr.name))
        lap.append(m['lap_var'])
        hf.append(m['hf_ratio'])
    lap = np.array(lap, dtype=np.float32)
    hf = np.array(hf, dtype=np.float32)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, lap_var=lap, hf_ratio=hf)
    return lap, hf


def select_on_candidates(method, frames, cand_idx, k, quality, overlap,
                         seed=0):
    """在训练候选帧（已剔除测试帧）上做选择

    各策略只看到 cand_idx 这个子序列，返回的是原始 frames 下标。
    这样测试帧绝不会被任何策略选中，避免测试集泄漏。
    """
    sub_frames = [frames[i] for i in cand_idx]
    n = len(cand_idx)
    if method == 'uniform':
        local = select_uniform(n, k)
    elif method == 'random':
        local = select_random(n, k, seed=seed)
    elif method == 'sharpest':
        local = select_sharpest_per_block(quality[cand_idx], k)
    elif method == 'ours':
        sub_ov = overlap[np.ix_(cand_idx, cand_idx)]
        local = select_coverage_greedy(sub_frames, k,
                                       quality=quality[cand_idx],
                                       overlap=sub_ov)
    else:
        raise ValueError(method)
    return [cand_idx[i] for i in local]


def process_scene(scene_dir, name, out_root, k_list, images_sub='images',
                  link_mode='hardlink', cache_dir='results/cache',
                  do_full=True):
    """处理单个场景，返回该场景所有子集的记录列表"""
    t0 = time.time()
    frames = load_colmap_frames(scene_dir)
    cams = load_intrinsics(scene_dir)
    cand_idx, test_idx = split_holdout(frames, LLFFHOLD)

    cache = os.path.join(cache_dir, f'{name.replace("/", "_")}_sharp.npz')
    lap, hf = compute_quality(scene_dir, frames, images_sub, cache)
    quality = 0.5 * _nz(lap) + 0.5 * _nz(hf)
    overlap, _ = covisibility_matrix(frames)

    scene_out = os.path.join(out_root, name.replace('/', '_'))
    recs = []

    if do_full:
        d = os.path.join(scene_out, 'full')
        export(scene_dir, d, cand_idx, test_idx, frames, cams,
               images_sub, link_mode)
        recs.append({'scene': name, 'method': 'full', 'K': len(cand_idx),
                     'dir': d.replace('\\', '/'),
                     'n_train': len(cand_idx), 'n_test': len(test_idx)})

    for k in k_list:
        if k > len(cand_idx):
            continue
        for m in METHODS:
            sel = select_on_candidates(m, frames, cand_idx, k,
                                       quality, overlap)
            d = os.path.join(scene_out, f'{m}_k{k}')
            export(scene_dir, d, sel, test_idx, frames, cams,
                   images_sub, link_mode)
            recs.append({'scene': name, 'method': m, 'K': k,
                         'dir': d.replace('\\', '/'),
                         'n_train': len(sel), 'n_test': len(test_idx),
                         'mean_quality': round(float(quality[sel].mean()), 4)})

    print(f'  {name}: {len(frames)} 帧 -> 候选 {len(cand_idx)} / '
          f'测试 {len(test_idx)}，导出 {len(recs)} 个子集，'
          f'{time.time()-t0:.1f}s')
    return recs, {'n_frames': len(frames), 'n_cand': len(cand_idx),
                  'n_test': len(test_idx),
                  'scale': round(scene_scale(frames), 4)}


# 测试集由子集内的 sparse/0/test.txt 指定（需配合 dataset_readers.py 的补丁）
TRAIN_CMD = ('python train.py -s "{src}" -m "{out}" '
             '--eval -r {res} --iterations {it} '
             '--test_iterations {it} --save_iterations {it} --quiet')


def main():
    ap = argparse.ArgumentParser(description='批量构建 3DGS 训练子集')
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='prepared')
    ap.add_argument('--scenes', nargs='*', default=None,
                    help='指定场景，如 tandt/truck；默认全部')
    ap.add_argument('--k', nargs='*', type=int,
                    default=[15, 25, 40, 60])
    ap.add_argument('--res', type=int, default=4)
    ap.add_argument('--iterations', type=int, default=7000)
    ap.add_argument('--link', default='hardlink',
                    choices=['hardlink', 'copy'])
    ap.add_argument('--no-full', action='store_true')
    args = ap.parse_args()

    from audit import build_scene_list
    scenes = build_scene_list(args.data)
    if args.scenes:
        want = set(args.scenes)
        scenes = [(n, d) for n, d in scenes if n in want]

    print(f'构建 {len(scenes)} 个场景，K={args.k}\n')
    all_recs, stats = [], {}
    for name, sdir in scenes:
        recs, st = process_scene(sdir, name, args.out, args.k,
                                 link_mode=args.link,
                                 do_full=not args.no_full)
        all_recs.extend(recs)
        stats[name] = st

    for r in all_recs:
        r['cmd'] = TRAIN_CMD.format(
            src=os.path.abspath(r['dir']).replace('\\', '/'),
            out=os.path.abspath(os.path.join(
                'output', r['scene'].replace('/', '_'),
                f'{r["method"]}_k{r["K"]}')).replace('\\', '/'),
            res=args.res, it=args.iterations)

    os.makedirs(args.out, exist_ok=True)
    mf = os.path.join(args.out, 'manifest.json')
    with open(mf, 'w', encoding='utf-8') as f:
        json.dump({'stats': stats, 'subsets': all_recs,
                   'llffhold': LLFFHOLD, 'res': args.res,
                   'iterations': args.iterations}, f,
                  ensure_ascii=False, indent=2)

    sh = os.path.join(args.out, 'run_all.sh')
    with open(sh, 'w', newline='\n') as f:
        f.write('#!/bin/bash\nset -e\ncd "$(dirname "$0")/../'
                'gaussian-splatting"\n')
        for r in all_recs:
            f.write(f'echo "=== {r["scene"]} {r["method"]} '
                    f'K={r["K"]} ==="\n{r["cmd"]}\n')
    print(f'\n共 {len(all_recs)} 个训练任务')
    print(f'清单: {mf}\n脚本: {sh}')


if __name__ == '__main__':
    main()
