"""按图像梯度幅值分档，看残余位姿误差造成的 PSNR 损失集中在哪里。

零训练，只读两个目录已渲染好的测试图。

## 判据（跑前写死）

设最高梯度档的 PSNR 差为 d_hi，最低档为 d_lo（都是 base 减 E3）：
  d_hi / d_lo > 2.0   -> 损失明显集中在细结构。方法针对高梯度区成立。
  d_hi / d_lo < 1.3   -> 损失基本均匀，"栅栏优势"这个切入点不成立，
                         得改为全局性改进，不要写只作用于细结构的模块。
  1.3 - 2.0           -> 弱集中，可以做但预期收益有限，需要再定值不值。

## 为什么用 GT 图算梯度而不是渲染图

渲染图的梯度已被位姿误差污染（细结构糊掉后梯度反而变小），拿它分档会把
"已经被破坏的区域"划到低梯度档里，系统性低估集中程度。GT 与两个条件都无关，
是唯一中立的分档依据。

## 为什么先算逐档 MSE 再转 PSNR

不能对每张图的 PSNR 求平均再比较：PSNR 是对数量，逐图平均会被少数极端图
拉偏。正确做法是把同一档的所有像素平方误差汇总成一个 MSE，再转一次 PSNR。

## 用法（12GB 机器，需要先 render 出测试图）

  python gaussian-splatting\\render.py -m output\\pose_s0_r0 --skip_train --quiet
  python gaussian-splatting\\render.py -m output\\e3_baked --skip_train --quiet
  python src\\grad_bins.py --base output\\pose_s0_r0 --noisy output\\e3_baked
"""
import os
import json
import argparse

import numpy as np


def load_gray(path):
    from PIL import Image
    a = np.asarray(Image.open(path).convert('RGB'), dtype=np.float64) / 255.0
    return a


def grad_mag(rgb):
    """GT 的灰度梯度幅值。中心差分，边界用 edge 填充避免假高梯度。"""
    g = rgb.mean(axis=2)
    p = np.pad(g, 1, mode='edge')
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
    return np.sqrt(gx * gx + gy * gy)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='干净位姿的模型目录')
    ap.add_argument('--noisy', required=True, help='带残余位姿误差的模型目录')
    ap.add_argument('--iter', type=int, default=30000)
    ap.add_argument('--nbins', type=int, default=4)
    ap.add_argument('--out', default='results/grad_bins.json')
    return ap.parse_args()


def sub(root, it, kind):
    return os.path.join(root, 'test', 'ours_{}'.format(it), kind)


def main():
    a = parse()
    d_gt = sub(a.base, a.iter, 'gt')
    d_b = sub(a.base, a.iter, 'renders')
    d_n = sub(a.noisy, a.iter, 'renders')
    for d in (d_gt, d_b, d_n):
        if not os.path.isdir(d):
            raise SystemExit('缺目录 {}\n先跑 render.py'.format(d))
    names = sorted(f for f in os.listdir(d_gt) if f.endswith('.png'))
    if not names:
        raise SystemExit('{} 里没有 png'.format(d_gt))
    print('[grad_bins] {} 张测试图'.format(len(names)))
    run(a, names, d_gt, d_b, d_n)


def run(a, names, d_gt, d_b, d_n):
    # 第一遍：收集全部 GT 梯度，用分位数定档边界。
    # 用分位数而不是等宽区间：梯度分布极度右偏，等宽会让最高档只剩几十个
    # 像素，统计量不稳。分位数保证每档像素数相同。
    mags = []
    for n in names:
        mags.append(grad_mag(load_gray(os.path.join(d_gt, n))).ravel())
    allm = np.concatenate(mags)
    qs = np.linspace(0, 100, a.nbins + 1)[1:-1]
    edges = np.percentile(allm, qs)
    print('[grad_bins] 档边界(梯度幅值) =',
          ' '.join('{:.4f}'.format(e) for e in edges))

    # 第二遍：逐档汇总平方误差。先累 SSE 和像素数，最后一次转 PSNR。
    nb = a.nbins
    sse_b = np.zeros(nb)
    sse_n = np.zeros(nb)
    cnt = np.zeros(nb, dtype=np.int64)
    for i, n in enumerate(names):
        gt = load_gray(os.path.join(d_gt, n))
        rb = load_gray(os.path.join(d_b, n))
        rn = load_gray(os.path.join(d_n, n))
        if rb.shape != gt.shape or rn.shape != gt.shape:
            raise SystemExit('{} 尺寸不一致'.format(n))
        idx = np.digitize(mags[i].reshape(gt.shape[:2]), edges)
        eb = ((rb - gt) ** 2).mean(axis=2)
        en = ((rn - gt) ** 2).mean(axis=2)
        for k in range(nb):
            m = idx == k
            c = int(m.sum())
            if c:
                cnt[k] += c
                sse_b[k] += float(eb[m].sum())
                sse_n[k] += float(en[m].sum())

    rows = []
    print('\n{:<6} {:>10} {:>9} {:>9} {:>8}'.format(
        '档', '像素数', 'base', 'E3', '差'))
    for k in range(nb):
        pb = 10 * np.log10(1.0 / (sse_b[k] / cnt[k]))
        pn = 10 * np.log10(1.0 / (sse_n[k] / cnt[k]))
        d = pb - pn
        tag = '{}/{}'.format(k + 1, nb)
        print('{:<6} {:>10d} {:>9.3f} {:>9.3f} {:>8.3f}'.format(
            tag, int(cnt[k]), pb, pn, d))
        rows.append(dict(bin=k + 1, pixels=int(cnt[k]), psnr_base=pb,
                         psnr_noisy=pn, delta=d))

    d_lo, d_hi = rows[0]['delta'], rows[-1]['delta']
    ratio = d_hi / d_lo if abs(d_lo) > 1e-9 else float('inf')
    verdict = ('集中在细结构' if ratio > 2.0 else
               '基本均匀' if ratio < 1.3 else '弱集中')
    print('\n[grad_bins] 最高档差 {:.3f} / 最低档差 {:.3f} = {:.2f} '
          '==> 判定：{}'.format(d_hi, d_lo, ratio, verdict))

    res = dict(edges=edges.tolist(), bins=rows, ratio=ratio,
               verdict=verdict, n_images=len(names))
    p = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', a.out))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('[grad_bins] 写入', p)


if __name__ == '__main__':
    main()
