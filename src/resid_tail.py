"""残余位姿误差的分布形状：区分"整体差一点"和"少数彻底失败"。

为什么要单独看：pose_residual 报的 mean 0.1164 / p95 0.1715 / max 1.5763
说明残余不是同分布的。最坏相机从 1.5953 只降到 1.5763（几乎没校正），
而 95% 的相机在 0.17 以下。这两种情况指向完全不同的方法：
  - 整体残余 0.12 度   -> 攻位姿优化的终点精度
  - 少数相机完全失败   -> 攻"为什么这些相机学不动"（可能是初始误差过大、
                          超出收敛域，或该视角监督不足）
用法：
  python src/resid_tail.py --resid results/pose_residual_truck.json
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resid', required=True, help='pose_residual 的 --out')
    ap.add_argument('--thresh', type=float, default=0.3,
                    help='判定"校正失败"的残余旋转阈值（度）。0.3 的由来：'
                         '退化曲线上 0.157 度已值 -2.93 dB，0.3 度的相机'
                         '肯定是在拖后腿，不是精度问题')
    a = ap.parse_args()

    j = json.load(open(a.resid, encoding='utf-8'))
    rows = j['per_cam']
    pre = np.array([r['pre_rot_deg'] for r in rows])
    res = np.array([r['res_rot_deg'] for r in rows])
    n = len(rows)

    print('相机 {} 个\n'.format(n))

    print('=== 残余旋转的分位数 ===')
    for q in (50, 75, 90, 95, 98, 99, 100):
        print('  p{:<3} {:.4f} 度'.format(q, float(np.percentile(res, q))))

    # 每个相机校正掉了多少比例，1.0 = 完全校正，0 = 完全没动
    ratio = 1.0 - res / np.maximum(pre, 1e-12)
    bad = res > a.thresh
    print('\n=== 校正失败的相机（残余 > {} 度）==='.format(a.thresh))
    print('  {} 个，占 {:.1%}'.format(int(bad.sum()), bad.sum() / n))
    if bad.any():
        print('  它们的注入误差 mean {:.4f} p95 {:.4f} max {:.4f} 度'.format(
            float(pre[bad].mean()), float(np.percentile(pre[bad], 95)),
            float(pre[bad].max())))
        print('  好相机的注入误差 mean {:.4f} max {:.4f} 度'.format(
            float(pre[~bad].mean()), float(pre[~bad].max())))
        print('  -> 若失败组的注入误差明显更大，说明存在收敛域上限')
        print('\n  最差 10 个：')
        for i in np.argsort(-res)[:10]:
            print('    {:<14} 注入 {:.4f} -> 残余 {:.4f}  (校正掉 {:.1%})'
                  .format(rows[i]['name'], pre[i], res[i], float(ratio[i])))

    # 去掉失败组后，剩下的残余是多少 —— 这个数才是"优化的真实精度上限"
    if bad.any():
        print('\n=== 剔除失败组后 ===')
        print('  残余 mean {:.4f} p95 {:.4f} max {:.4f} 度'.format(
            float(res[~bad].mean()), float(np.percentile(res[~bad], 95)),
            float(res[~bad].max())))
        print('  对比全体 mean {:.4f} 度：{:.1%} 的相机把均值抬高了 {:.4f}'
              .format(float(res.mean()), bad.sum() / n,
                      float(res.mean() - res[~bad].mean())))

    # 注入误差与残余的关系：看是不是初始误差越大越学不动
    print('\n=== 注入误差分档看校正率 ===')
    edges = [0, 0.4, 0.8, 1.2, 10.0]
    for lo, hi in zip(edges, edges[1:]):
        m = (pre >= lo) & (pre < hi)
        if not m.any():
            continue
        print('  注入 [{:.1f},{:.1f}) 度  {:>3} 个  '
              '残余 mean {:.4f}  校正率 mean {:.1%}  失败 {} 个'.format(
                  lo, hi, int(m.sum()), float(res[m].mean()),
                  float(ratio[m].mean()), int((res[m] > a.thresh).sum())))
    print('\n  若校正率随注入误差单调下降 -> 收敛域问题，方法该做粗到细或重初始化')
    print('  若各档校正率相近而失败散布各档 -> 与初始误差无关，'
          '更可能是该视角监督不足')

    # 平移侧同样看一眼，判断失败是不是六自由度一起失败
    rt_pre = np.array([r['pre_trans'] for r in rows])
    rt_res = np.array([r['res_trans'] for r in rows])
    print('\n=== 平移 ===')
    print('  全体残余 mean {:.5f}  p95 {:.5f}  max {:.5f}'.format(
        float(rt_res.mean()), float(np.percentile(rt_res, 95)),
        float(rt_res.max())))
    if bad.any():
        print('  旋转失败组的平移残余 mean {:.5f}（全体 {:.5f}）'.format(
            float(rt_res[bad].mean()), float(rt_res.mean())))
        print('  -> 明显更大说明是整个 se(3) 没收敛，而非只有旋转分量出问题')
    c = float(np.corrcoef(res, rt_res)[0, 1])
    print('  旋转残余与平移残余的相关系数 {:.3f}'.format(c))


if __name__ == '__main__':
    main()
