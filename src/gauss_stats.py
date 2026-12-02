"""比较两个模型的高斯尺度分布，验证"位姿噪声导致高斯膨胀"的机制假设。

零训练，只读两个 point_cloud.ply。

## 机制假设

位姿有残余误差时，同一处细结构在不同视角投影位置不一致。小高斯时中时不中，
大高斯始终命中一部分，于是优化偏向把高斯撑大，细结构被吞进糊团 —— 这能解释
grad_bins.py 测到的四档单调递增（1.231/2.048/3.318/4.271 dB）。

## 判据（跑前写死）

看 E3 相对 base 的**几何平均尺度**变化 r（用几何平均而非算术平均：scale 由
exp(_scaling) 得到，分布近似对数正态，算术平均会被极少数巨大高斯主导）：
  r > +10%  -> 膨胀显著，机制成立。方法写"位姿收敛后对细结构处高斯施加
               反膨胀压力"。
  r < +3%   -> 机制不成立。不要写抑制膨胀的模块，改从别处入手
               （细结构损失被重新分配而非被膨胀吞掉，需另找解释）。
  +3%~+10%  -> 弱支持，需结合高斯总数与小高斯占比一起判断，见下。

辅助量（不单独作判据，用来确认方向一致）：
- 高斯总数：膨胀机制下 E3 应更少（大高斯覆盖同样区域需要的个数少）
- 小高斯占比（最小轴 < base 的 25 分位）：E3 应下降
- 各向异性 max/min 轴比：栅栏这类结构靠细长高斯表达，E3 应更低（更趋于团块）

## 用法

  python src/gauss_stats.py --base output/pose_s0_r0 --noisy output/e3_baked
"""
import os
import json
import argparse

import numpy as np
from plyfile import PlyData


def load_scales(model_dir, it=30000):
    """读 ply 的 scale_0/1/2，返回 exp 后的真实尺度 (N,3)。

    3DGS 存的是 log 尺度（GaussianModel 用 exp 作激活），必须先 exp，
    直接统计 log 值会把"尺度翻倍"读成一个不可比的加法差。
    """
    p = os.path.join(model_dir, 'point_cloud',
                     'iteration_{}'.format(it), 'point_cloud.ply')
    if not os.path.isfile(p):
        raise SystemExit('缺文件 {}'.format(p))
    v = PlyData.read(p)['vertex']
    s = np.stack([np.asarray(v['scale_{}'.format(i)], dtype=np.float64)
                  for i in range(3)], axis=1)
    return np.exp(s)


def describe(s, small_thresh=None):
    mn = s.min(axis=1)
    mx = s.max(axis=1)
    # 几何平均：对 log 取均值再 exp，等价且数值更稳
    gmean = float(np.exp(np.log(s).mean()))
    d = dict(n=int(s.shape[0]), gmean=gmean,
             median_min_axis=float(np.median(mn)),
             p25_min_axis=float(np.percentile(mn, 25)),
             aniso_median=float(np.median(mx / np.maximum(mn, 1e-12))))
    if small_thresh is not None:
        d['small_frac'] = float((mn < small_thresh).mean())
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--noisy', required=True)
    ap.add_argument('--iter', type=int, default=30000)
    ap.add_argument('--out', default='results/gauss_stats.json')
    a = ap.parse_args()

    sb = load_scales(a.base, a.iter)
    sn = load_scales(a.noisy, a.iter)
    # 小高斯阈值统一用 base 的 25 分位，两边同尺子
    th = float(np.percentile(sb.min(axis=1), 25))
    b = describe(sb, th)
    n = describe(sn, th)

    r = n['gmean'] / b['gmean'] - 1.0
    print('{:<18} {:>14} {:>14}'.format('', 'base', 'E3'))
    for k, lab in [('n', '高斯总数'), ('gmean', '几何平均尺度'),
                   ('median_min_axis', '最小轴中位数'),
                   ('small_frac', '小高斯占比'),
                   ('aniso_median', '各向异性中位数')]:
        f = '{:>14d}' if k == 'n' else '{:>14.5f}'
        print(('{:<18} ' + f + ' ' + f).format(lab, b[k], n[k]))

    verdict = ('膨胀显著，机制成立' if r > 0.10 else
               '机制不成立' if r < 0.03 else '弱支持，看辅助量')
    print('\n[gauss_stats] 几何平均尺度变化 r = {:+.2%} ==> 判定：{}'.format(
        r, verdict))
    print('[gauss_stats] 辅助方向：高斯数 {:+.1%}，小高斯占比 {:+.1%}，'
          '各向异性 {:+.1%}（膨胀机制下三者都应为负）'.format(
              n['n'] / b['n'] - 1, n['small_frac'] / b['small_frac'] - 1,
              n['aniso_median'] / b['aniso_median'] - 1))

    p = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', a.out))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(dict(base=b, noisy=n, gmean_ratio=r, verdict=verdict),
                  f, indent=2, ensure_ascii=False)
    print('[gauss_stats] 写入', p)


if __name__ == '__main__':
    main()
