"""E1 门槛用错了物理量，用回传的 json 重算 —— 不重跑渲染。

两个错，都在我这边：
 1 门槛 1.5 倍是跨场景配对算出来的（0.180/0.093=1.94），实际同场景配对是
   plant_F 0.1798/0.0755=2.38、zither_M 0.1261/0.0958=1.32。1.32 < 1.5，
   于是已知有量程的 recall 在 zither_M 上被判成"无量程"，E+ 阳性对照 FAIL。
 2 更根本：thin 与 edge 是同一视角上的**配对**观测，显著性该用配对差值的
   标准差，不是两组各自的组内 sd。组内 sd 混进了视角本身的难易差异
   （不同视角的细长结构量、距离、角度都不同），那部分在配对相减时本就抵消。

门槛只许用对照组标定：recall（已知有量程）必须过、psnr（已知无量程）必须
不过。标定时不看任何待测量的数值。
"""
import os
import sys
import json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
KEYS = ('recall', 'psnr', 'ssim', 'lpips', 'amp_keep', 'fwhm_swell')
SMALL_BETTER = ('lpips', 'fwhm_swell')


def paired(rows, key):
    sign = -1.0 if key in SMALL_BETTER else 1.0
    t = np.array([r['thin'].get(key, np.nan) for r in rows], float)
    e = np.array([r['edge'].get(key, np.nan) for r in rows], float)
    ok = np.isfinite(t) & np.isfinite(e)
    d = sign * (e - t)[ok]
    n = len(d)
    sd_p = float(d.std(ddof=1))
    sd_g = max(float(t[ok].std(ddof=1)), float(e[ok].std(ddof=1)))
    mean = float(d.mean())
    tstat = mean / (sd_p / np.sqrt(n)) if sd_p > 0 else np.inf
    # Wilcoxon 符号秩（正态近似，n>=19 够用），双侧
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    wp = float(r[d > 0].sum())
    mu, sg = n * (n + 1) / 4.0, np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (wp - mu) / sg if sg > 0 else 0.0
    return dict(n=n, mean=mean, sd_paired=sd_p, sd_group=sd_g,
                ratio_paired=abs(mean) / sd_p if sd_p > 0 else np.inf,
                ratio_group=abs(mean) / sd_g if sd_g > 0 else np.inf,
                same=int((d > 0).sum()), t=float(tstat), z=float(z))


def main():
    for tag in ('sc_plantF_R0', 'sc_zitherM_R0'):
        p = os.path.join(ROOT, 'results', 'thinperc_%s.json' % tag)
        if not os.path.isfile(p):
            print('缺', p)
            continue
        d = json.load(open(p, encoding='utf-8'))
        rows = d['res']['30000']['per_view']
        print('\n=== %s  iter=30000  n=%d ===' % (tag, len(rows)))
        print('%-11s %9s %9s %9s %8s %8s %7s %8s'
              % ('量', '配对均差', '配对sd', '组内sd', '配对比值',
                 '组内比值', '同向', 'Wilcoxon z'))
        for k in KEYS:
            s = paired(rows, k)
            print('%-11s %+9.4f %9.4f %9.4f %8.2f %8.2f %3d/%-3d %8.2f'
                  % (k, s['mean'], s['sd_paired'], s['sd_group'],
                     s['ratio_paired'], s['ratio_group'], s['same'],
                     s['n'], s['z']))


if __name__ == '__main__':
    main()
