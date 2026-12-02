# -*- coding: utf-8 -*-
"""核心验证：移动的阴影边缘会不会把 se3 位姿优化带偏？

这是方法能否立住的前提。不依赖单应对齐（shadow_probe 的 S1 受对齐质量
污染，相关系数 -0.782），直接在 3DGS 里做受控实验：

  1. 取干净位姿模型与真值图，位姿不动
  2. 往真值图上贴一条**合成阴影**（乘性压暗 + 软边），模拟时段变化
  3. 跑 se3 测试时位姿优化，看相机被拉走多少
  4. 对照：贴一条同样面积但**无边缘**的全局压暗（不该拉走相机）

判据（跑前写死）：
  B1  阴影组 rot 增量 > 无边缘组的 3 倍         => 污染由边缘而非亮度引起
  B2  阴影组 rot 增量 > 0.02 deg                => 幅度可测，不是数值噪声
两条都过，"阴影边缘污染位姿"才算在 3DGS 内部被证实。

复用 se3_testopt 的裁剪 / Subset / MovedCam / se3 指数映射，不重写。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'gaussian-splatting'))

import se3_testopt as S

MODEL = 'output/pose_s0_r0'


def soft_shadow(H, W, frac=0.30, atten=0.55, blur=25, seed=0):
    """合成一条斜向软边阴影：乘性压暗 + 高斯软边。

    frac  阴影覆盖面积比例（近似）
    atten 阴影区亮度乘子（0.55 = 压暗 45%，接近实拍时段差）
    blur  软边宽度（像素），太硬会像几何边缘，太软就没梯度
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng = np.random.RandomState(seed)
    th = rng.uniform(0.6, 1.0)            # 斜向，避免与图像主结构平行
    n = np.array([np.cos(th), np.sin(th)], np.float32)
    d = (xx / W) * n[0] + (yy / H) * n[1]
    t = np.quantile(d, 1.0 - frac)
    m = (d > t).astype(np.float32)
    k = blur * 2 + 1
    import cv2
    m = cv2.GaussianBlur(m, (k, k), blur / 2.0)
    return 1.0 - (1.0 - atten) * m        # 乘子图，阴影区 -> atten


def flat_dim(H, W, frac=0.30, atten=0.55):
    """对照组：同等能量的**全局**压暗，无空间边缘。

    压暗强度取与 soft_shadow 相同的平均乘子，这样两组总亮度变化一致，
    差别只在有没有边缘。这是 B1 判据的关键对照。
    """
    mean_mult = 1.0 - (1.0 - atten) * frac
    return np.full((H, W), mean_mult, np.float32)


def run(iters=300, lr=1e-4, crop=40, limit=8, margin=200.0, frac=0.30,
        atten=0.55, blur=25, out='results/shadow_bias.json'):
    g, cams, pipe = S.setup(MODEL)
    bg = torch.zeros(3, device='cuda')
    S._props(type(g))
    cams = cams[:limit]
    rows = {'clean': [], 'shadow': [], 'flat': []}
    for i, cam in enumerate(cams):
        H, W = int(cam.image_height), int(cam.image_width)
        orig = cam.original_image.detach().clone()
        idx = S.cull(cam, g, margin)
        for mode in ['clean', 'shadow', 'flat']:
            if mode == 'clean':
                mult = None
            elif mode == 'shadow':
                mult = soft_shadow(H, W, frac, atten, blur, seed=i)
            else:
                mult = flat_dim(H, W, frac, atten)
            if mult is None:
                cam.original_image = orig
            else:
                m = torch.from_numpy(mult).cuda()[None]
                cam.original_image = (orig.cuda() * m).clamp(0, 1)
            with S.Subset(g, idx):
                r = S.optimize_view(cam, g, pipe, bg, iters, lr, crop)
            rows[mode].append(r)
            print('  [{:2d}/{:2d}] {:10s} {} {:.4f}->{:.4f} ({:+.4f}) '
                  'rot={:.4f}deg trans={:.4f}'
                  .format(i + 1, len(cams), mode, r['view'], r['before'],
                          r['after'], r['gain'], r['rot_deg'], r['trans']),
                  flush=True)
        cam.original_image = orig
    return rows, out


def judge(rows):
    def agg(k, f):
        return float(np.mean([r[f] for r in rows[k]]))
    rc, rs, rf = agg('clean', 'rot_deg'), agg('shadow', 'rot_deg'), \
        agg('flat', 'rot_deg')
    tc, ts, tf = agg('clean', 'trans'), agg('shadow', 'trans'), \
        agg('flat', 'trans')
    j = dict(rot_clean=rc, rot_shadow=rs, rot_flat=rf,
             tr_clean=tc, tr_shadow=ts, tr_flat=tf,
             ratio_shadow_flat=rs / max(1e-9, rf),
             ratio_shadow_clean=rs / max(1e-9, rc))
    j['B1_pass'] = bool(rs > 3.0 * rf)
    j['B2_pass'] = bool(rs > 0.02)
    j['passed'] = bool(j['B1_pass'] and j['B2_pass'])
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--crop', type=int, default=40)
    ap.add_argument('--limit', type=int, default=8)
    ap.add_argument('--margin', type=float, default=200.0)
    ap.add_argument('--frac', type=float, default=0.30)
    ap.add_argument('--atten', type=float, default=0.55)
    ap.add_argument('--blur', type=int, default=25)
    ap.add_argument('--out', default='results/shadow_bias.json')
    a = ap.parse_args()
    rows, out = run(a.iters, a.lr, a.crop, a.limit, a.margin, a.frac,
                    a.atten, a.blur, a.out)
    j = judge(rows)
    print('\n干净 rot={rot_clean:.4f}  阴影 rot={rot_shadow:.4f}  '
          '全局压暗 rot={rot_flat:.4f}'.format(**j))
    print('判据 B1 阴影/全局压暗 = {:.2f} (>3) => {}'
          .format(j['ratio_shadow_flat'], j['B1_pass']))
    print('判据 B2 阴影 rot {:.4f} (>0.02) => {}'
          .format(j['rot_shadow'], j['B2_pass']))
    print('=> {}'.format('通过' if j['passed'] else '不通过'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(cfg=vars(a), rows=rows, judge=j),
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('已写出', out)


if __name__ == '__main__':
    main()
