"""base vs ours 的细长结构分区对比评测，输出可直接回传的 json。

与 eval_masked.py 的区别：那个测单个模型，这个做配对比较，
并输出论文表格需要的全部列 + 高斯形状统计。

用法：
  python compare_thin.py -s ../data/tandt/truck --masks ../results/masks/truck \
      --base ../output/base_truck --ours ../output/ours_truck \
      -i images --out ../results/cmp_truck.json
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from eval_masked import evaluate  # noqa: E402


def ply_shape_stats(model_path, iteration=-1):
    """统计重建结果里高斯的形状分布。

    方法若真的保住了细长结构，ours 的细长高斯占比应高于 base，
    且极端针状（细长比 > 20）的比例不应暴涨 —— 后者是退化的标志，
    需要一并报告，否则"细长比变高"也可能是变差了。
    """
    from plyfile import PlyData
    pc = os.path.join(model_path, 'point_cloud')
    its = sorted(int(d.split('_')[1]) for d in os.listdir(pc)
                 if d.startswith('iteration_'))
    it = its[-1] if iteration < 0 else iteration
    v = PlyData.read(os.path.join(pc, f'iteration_{it}',
                                  'point_cloud.ply'))['vertex']
    s = np.exp(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], 1))
    s = np.sort(s, axis=1)
    ratio = s[:, 2] / (s[:, 1] + 1e-8)
    return {
        'iteration': it,
        'n_gauss': int(len(v)),
        'thin_frac': float((ratio > 3).mean()),
        'needle_frac': float((ratio > 20).mean()),
        'ratio_median': float(np.median(ratio)),
        'ratio_p99': float(np.percentile(ratio, 99)),
    }


def main():
    ap = argparse.ArgumentParser(description='base vs ours 配对评测')
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('--masks', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('--iteration', type=int, default=-1)
    ap.add_argument('--out', default=None)
    ap.add_argument('-r', '--resolution', type=int, default=-1,
                    help='必须与训练时的 -r 一致')
    args = ap.parse_args()

    res = {'resolution': args.resolution}
    for tag, mp in (('base', args.base), ('ours', args.ours)):
        rows, agg = evaluate(mp, args.source, args.masks, args.images,
                             args.iteration, 'test', None, None,
                             args.resolution)
        res[tag] = {'agg': agg, 'per_view': rows,
                    'shape': ply_shape_stats(mp, args.iteration)}

    b, o = res['base']['agg'], res['ours']['agg']
    # 配对显著性：细长区 PSNR 的逐视角提升
    bn = {r['name']: r['psnr_in'] for r in res['base']['per_view']}
    on = {r['name']: r['psnr_in'] for r in res['ours']['per_view']}
    common = sorted(set(bn) & set(on))
    d = np.array([on[k] - bn[k] for k in common])
    try:
        from scipy import stats
        pv = float(stats.wilcoxon(d).pvalue) if len(d) > 5 else float('nan')
    except Exception:
        pv = float('nan')
    res['delta'] = {
        'n_paired': len(common),
        'psnr_in': o['psnr_in'] - b['psnr_in'],
        'psnr_out': o['psnr_out'] - b['psnr_out'],
        'psnr_all': o['psnr_all'] - b['psnr_all'],
        'gap_vs_ctrl': o['gap_vs_ctrl'] - b['gap_vs_ctrl'],
        'win_frac': float((d > 0).mean()) if len(d) else float('nan'),
        'wilcoxon_p': pv,
    }

    print('\n{:<16}{:>10}{:>10}{:>10}'.format('指标', 'base', 'ours', 'Δ'))
    for k in ('psnr_all', 'psnr_in', 'psnr_out', 'psnr_ctrl', 'gap_vs_ctrl'):
        print('{:<16}{:>10.4f}{:>10.4f}{:>+10.4f}'.format(k, b[k], o[k],
                                                          o[k] - b[k]))
    print('\n细长区提升 {:+.4f} dB，{:.0f}% 视角为正，p={:.2e}'.format(
        res['delta']['psnr_in'], res['delta']['win_frac'] * 100, pv))
    print('\n{:<16}{:>12}{:>12}'.format('形状', 'base', 'ours'))
    for k in ('n_gauss', 'thin_frac', 'needle_frac', 'ratio_p99'):
        print('{:<16}{:>12}{:>12}'.format(
            k, round(res['base']['shape'][k], 4),
            round(res['ours']['shape'][k], 4)))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print('->', args.out)


if __name__ == '__main__':
    main()
