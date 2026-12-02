"""对比若干模型存盘点的高斯形状分布，确认 rank 正则是否真的生效。

只读 point_cloud ply 里的 scale 字段，不碰渲染，因此不需要 CUDA 扩展，
任何有 plyfile/numpy 的 python 都能跑。

用法：
    python src/check_erank.py output/rank_R0 output/rank_R1
    python src/check_erank.py output/rank_R0 --iteration 7000

判定口径（docs/rank_premise.md 步骤 2）：
正则生效 = R1 的 erank 中位数明显高于 R0，且 er<1.5 占比明显下降。
若两者接近，说明 λ 太小，按条款 4 调 λ 重跑并记录每次尝试，
**不是**降低 P1/P2/P3。
"""
import argparse
import os
import sys

import numpy as np


def latest_iter(model):
    pc = os.path.join(model, 'point_cloud')
    if not os.path.isdir(pc):
        return None
    its = []
    for d in os.listdir(pc):
        if d.startswith('iteration_'):
            try:
                its.append(int(d.split('_')[1]))
            except ValueError:
                pass
    return max(its) if its else None


def load_scaling(model, iteration):
    """返回 (N,3) 的真实尺度。ply 里存的是 log 尺度，要 exp 回来。"""
    from plyfile import PlyData
    path = os.path.join(model, 'point_cloud',
                        'iteration_%d' % iteration, 'point_cloud.ply')
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    v = PlyData.read(path)['vertex']
    s = np.stack([np.asarray(v['scale_%d' % i]) for i in range(3)], axis=1)
    return np.exp(s.astype(np.float64))


def effective_rank(scaling, eps=1e-12):
    """与 src/rank_reg.py 完全同一公式的 numpy 版，特征值取 s**2。"""
    lam = scaling ** 2
    p = lam / np.maximum(lam.sum(axis=1, keepdims=True), eps)
    ent = -(p * np.log(np.maximum(p, eps))).sum(axis=1)
    return np.exp(ent)


def stats(scaling):
    er = effective_rank(scaling)
    srt = np.sort(scaling, axis=1)          # 升序
    ratio = srt[:, 2] / np.maximum(srt[:, 0], 1e-12)
    return {
        'n': int(scaling.shape[0]),
        'er_median': float(np.median(er)),
        'er_mean': float(er.mean()),
        'frac_lt_1.5': float((er < 1.5).mean()),
        'frac_lt_2.0': float((er < 2.0).mean()),
        'ratio_median': float(np.median(ratio)),
    }


def main():
    ap = argparse.ArgumentParser(description='对比模型的高斯 effective rank 分布')
    ap.add_argument('models', nargs='+')
    ap.add_argument('--iteration', type=int, default=None,
                    help='默认各自取最大存盘点')
    args = ap.parse_args()

    rows = []
    for m in args.models:
        it = args.iteration or latest_iter(m)
        if it is None:
            print('跳过 %s：没有 point_cloud/iteration_* 存盘点' % m)
            continue
        s = stats(load_scaling(m, it))
        s['model'] = os.path.basename(m.rstrip('/\\'))
        s['iteration'] = it
        rows.append(s)

    if not rows:
        sys.exit('没有可读的模型')

    # 表头用 ASCII：Windows 控制台默认 gbk，中文表头会乱码
    hdr = ('%-14s %6s %9s %8s %8s %8s %8s'
           % ('model', 'iter', 'N', 'er_med', 'er_avg', 'er<1.5', 'ratio'))
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        print('%-14s %6d %9d %8.3f %8.3f %7.1f%% %8.1f'
              % (r['model'], r['iteration'], r['n'], r['er_median'],
                 r['er_mean'], 100 * r['frac_lt_1.5'], r['ratio_median']))

    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        print('\n%s -> %s: er_med %+.3f, er<1.5 %+.1f pt'
              % (a['model'], b['model'],
                 b['er_median'] - a['er_median'],
                 100 * (b['frac_lt_1.5'] - a['frac_lt_1.5'])))


if __name__ == '__main__':
    main()
