"""细长结构净差距随训练迭代的变化曲线。

目的：单个 checkpoint 上测到的净差距（对照区 PSNR - 掩膜内 PSNR）无法区分两种
情形——
  (a) 细长结构只是**收敛更慢**，训练足够久后差距会收敛到 0；
  (b) 细长结构存在**表示能力上限**，差距随迭代收敛到一个正的平台。
方向一的前提要求是 (b)。只有差距在 7000/30000 迭代后依然稳定为正，
"3DGS 对细长结构存在系统性劣势"才是一个可写进论文的前提，
否则正确的结论只是"训练不足"。

用法：
  python eval_curve.py -m ../output/curve_truck -s ../data/tandt/truck \
      --masks ../results/masks/truck --iters 1000 2000 3000 5000 7000 \
      --out ../results/curve_truck.json
脚本本身不训练，只遍历已存在的 point_cloud/iteration_* 目录。
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from eval_masked import evaluate  # noqa: E402


def available_iters(model_path):
    """列出模型目录下已保存的迭代号，升序"""
    pc = os.path.join(model_path, 'point_cloud')
    if not os.path.isdir(pc):
        return []
    out = []
    for d in os.listdir(pc):
        if d.startswith('iteration_'):
            try:
                out.append(int(d.split('_')[1]))
            except ValueError:
                continue
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description='净差距-迭代曲线')
    ap.add_argument('-m', '--model', required=True)
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('--masks', required=True)
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('--iters', type=int, nargs='*', default=None,
                    help='要评测的迭代号；缺省则用目录下全部')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default=None)
    ap.add_argument('-r', '--resolution', type=int, default=-1,
                    help='必须与训练时的 -r 一致，否则 PSNR 不是协议内的值')
    args = ap.parse_args()

    have = available_iters(args.model)
    if not have:
        raise SystemExit(f'{args.model} 下没有 point_cloud/iteration_*')
    iters = [i for i in (args.iters or have) if i in have]
    miss = sorted(set(args.iters or []) - set(have))
    if miss:
        print('跳过尚未保存的迭代:', miss)
    print('将评测:', iters)

    recs = []
    for it in iters:
        _, agg = evaluate(args.model, args.source, args.masks,
                          args.images, it, args.split, None, None,
                          args.resolution)
        agg['iteration'] = it
        agg['resolution'] = args.resolution
        recs.append(agg)
        print(f'iter {it:>6}  in={agg["psnr_in"]:.3f}  '
              f'ctrl={agg["psnr_ctrl"]:.3f}  '
              f'净差距={agg["gap_vs_ctrl"]:+.3f} dB')

    print('\n{:>8} {:>9} {:>9} {:>9} {:>10}'.format(
        '迭代', '整图', '掩膜内', '对照区', '净差距'))
    for r in recs:
        print('{:>8} {:>9.3f} {:>9.3f} {:>9.3f} {:>+10.3f}'.format(
            r['iteration'], r['psnr_all'], r['psnr_in'],
            r['psnr_ctrl'], r['gap_vs_ctrl']))

    if len(recs) >= 3:
        # 净差距对 log(迭代) 的斜率：显著为负说明差距在被训练抹平（情形 a）
        x = np.log([r['iteration'] for r in recs])
        y = np.array([r['gap_vs_ctrl'] for r in recs])
        k = np.polyfit(x, y, 1)[0]
        print(f'\n净差距 ~ log(iter) 斜率 {k:+.3f} dB/e-fold')
        print('斜率接近 0 且差距为正 -> 支持表示能力上限（方向一前提成立）')

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(recs, f, ensure_ascii=False, indent=2)
        print('->', args.out)


if __name__ == '__main__':
    main()
