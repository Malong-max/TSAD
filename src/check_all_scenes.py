# -*- coding: utf-8 -*-
"""跨场景校验：统计 11 个场景的选帧指标，确认结论不是单场景特例"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_io import load_colmap_frames
from export_subset import split_holdout

METHODS = ('uniform', 'random', 'sharpest', 'ours')


def max_view_gap(frames, cand, sel):
    """未选候选帧到最近选中帧的最大距离（6维视角空间）"""
    from selector import viewpoint_features
    feat = viewpoint_features(frames)
    ssel = set(sel)
    rest = [i for i in cand if i not in ssel]
    if not rest:
        return 0.0
    d = np.linalg.norm(feat[rest][:, None] - feat[sel][None], axis=2)
    dm = d.min(axis=1)
    return float(dm.max()), float(dm.mean())


def main():
    with open('prepared/manifest.json', encoding='utf-8') as f:
        mf = json.load(f)

    rows = []
    for scene in sorted(mf['stats'].keys()):
        sdir = os.path.join('data', *scene.split('/'))
        frames = load_colmap_frames(sdir)
        cand, _ = split_holdout(frames, mf['llffhold'])
        name2i = {fr.name: i for i, fr in enumerate(frames)}
        for k in sorted(set(s['K'] for s in mf['subsets']
                            if s['method'] != 'full')):
            for m in METHODS:
                rec = next((s for s in mf['subsets']
                            if s['scene'] == scene and s['method'] == m
                            and s['K'] == k), None)
                if rec is None:
                    continue
                with open(os.path.join(rec['dir'], 'subset_meta.json'),
                          encoding='utf-8') as f:
                    meta = json.load(f)
                sel = [name2i[n] for n in meta['train_names']]
                mx, mn = max_view_gap(frames, cand, sel)
                rows.append({'scene': scene, 'method': m, 'K': k,
                             'max_gap': round(mx, 4),
                             'mean_gap': round(mn, 4),
                             'quality': rec['mean_quality']})

    with open('results/cross_scene.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    # 汇总：各指标上 ours 相对 uniform 的胜负
    print(f'{"指标":<12}{"ours 胜":>8}{"uniform 胜":>11}'
          f'{"ours 均值":>11}{"uniform 均值":>13}')
    print('-' * 56)
    for key, better_small in (('max_gap', True), ('mean_gap', True),
                              ('quality', False)):
        win = lose = 0
        vo, vu = [], []
        for scene in mf['stats']:
            for k in set(r['K'] for r in rows):
                o = next((r for r in rows if r['scene'] == scene
                          and r['method'] == 'ours' and r['K'] == k), None)
                u = next((r for r in rows if r['scene'] == scene
                          and r['method'] == 'uniform' and r['K'] == k),
                         None)
                if not o or not u:
                    continue
                vo.append(o[key])
                vu.append(u[key])
                if (o[key] < u[key]) == better_small:
                    win += 1
                else:
                    lose += 1
        print(f'{key:<12}{win:>8}{lose:>11}'
              f'{np.mean(vo):>11.4f}{np.mean(vu):>13.4f}')
    print(f'\n共 {len(rows)} 条记录 -> results/cross_scene.json')


if __name__ == '__main__':
    main()
