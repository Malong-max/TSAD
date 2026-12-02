# -*- coding: utf-8 -*-
"""验证位姿污染机制：跨时段的外观残差是否集中在强图像梯度处。

机制（见 docs 推导）：位姿梯度 g = Σ r(u)·∇I(u)ᵀ·J(u)。
几何错位与阴影移动产生的残差**形式相同**，优化器无法区分。
但只有落在强 ∇I 处的残差才会产生显著位姿梯度。

本脚本做的事：取同场景不同时段两帧，用 SIFT+单应几何对齐（消掉视角差），
剩下的残差即纯外观变化。然后测这些残差在强梯度处的集中度。

判据（跑前写死）：
  S1  强梯度处残差能量占比 > 2 倍面积占比  => 污染机制成立
  S2  阴影边缘贡献 > 高光边缘贡献          => 该加权阴影而非镜面
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = 'data/video_myself/video_myself'
SLOTS = ['am', 'noon', 'pm']


def content(g):
    """裁掉竖屏视频左右黑边。"""
    col = g.mean(0)
    nz = np.where(col > 8)[0]
    return (nz[0], nz[-1] + 1) if len(nz) else (0, g.shape[1])


def grab(f, k=6):
    c = cv2.VideoCapture(f)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(n * 0.15, n * 0.85, k).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = c.read()
        if ok:
            x0, x1 = content(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            out.append(im[:, x0:x1])
    c.release()
    return out


def files(scene, slot):
    a = sorted(glob.glob('{}/{}/{}/*.mp4'.format(ROOT, scene, slot)))
    b = sorted(glob.glob('{}/{}/*_{}_*.mp4'.format(ROOT, scene, slot)))
    return a + b


def scenes():
    return sorted(d for d in os.listdir(ROOT)
                  if os.path.isdir(os.path.join(ROOT, d)))


def align(a, b):
    """用 SIFT+RANSAC 单应把 b 对齐到 a，返回对齐图与内点掩膜。

    单应只在近平面/纯旋转下严格成立，这里不要求严格 —— 目的是消掉
    大部分视角差，让剩余残差以外观变化为主。返回 None 表示对不上。
    """
    sift = cv2.SIFT_create(6000)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None
    m = cv2.BFMatcher().knnMatch(db, da, k=2)
    good = [x for x, y in m if x.distance < 0.75 * y.distance]
    if len(good) < 40:
        return None
    src = np.float32([kb[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
    dst = np.float32([ka[x.trainIdx].pt for x in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or inl is None or inl.sum() < 30:
        return None
    h, w = ga.shape
    wb = cv2.warpPerspective(b, H, (w, h))
    valid = cv2.warpPerspective(np.ones_like(gb), H, (w, h)) > 0.99
    return wb, valid, int(inl.sum()), len(good)


def analyse(a, wb, valid):
    """测残差在强梯度处的集中度，并分解为阴影侧/高光侧。"""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 先做全局增益+偏置校正，消掉自动曝光带来的整体明暗差，
    # 否则残差会被全局亮度差主导，测不出"集中在边缘"这件事。
    v = valid & (ga > 5) & (gb > 5)
    if v.sum() < 5000:
        return None
    A = np.stack([gb[v], np.ones(int(v.sum()), np.float32)], 1)
    k, c = np.linalg.lstsq(A, ga[v], rcond=None)[0]
    gb = gb * k + c
    r = np.abs(ga - gb) * v

    gx = cv2.Sobel(ga, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(ga, cv2.CV_32F, 0, 1, 3)
    mag = np.sqrt(gx * gx + gy * gy)
    hi = (mag > np.percentile(mag[v], 90)) & v   # 前10%强梯度
    e_all = float((r[v] ** 2).sum())
    e_hi = float((r[hi] ** 2).sum()) if hi.sum() else 0.0
    area = float(hi.sum()) / float(v.sum())
    conc = (e_hi / max(1e-9, e_all)) / max(1e-9, area)

    # 分解：残差处原图偏暗 => 阴影侧；偏亮且低饱和 => 高光侧
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    dark = (ga < ga[v].mean() * 0.7)
    spec = (hsv[:, :, 2] > 230) & (hsv[:, :, 1] < 45)
    e_dark = float((r[hi & dark] ** 2).sum()) if (hi & dark).sum() else 0.0
    e_spec = float((r[hi & spec] ** 2).sum()) if (hi & spec).sum() else 0.0
    return dict(conc=conc, area=area, e_all=e_all, e_hi=e_hi,
                sh_frac=e_dark / max(1e-9, e_hi),
                sp_frac=e_spec / max(1e-9, e_hi),
                rmse=float(np.sqrt((r[v] ** 2).mean())), k=float(k), c=float(c))


def run(out='results/shadow_probe.json'):
    res = {}
    for s in scenes():
        for i in range(3):
            for j in range(i + 1, 3):
                fa, fb = files(s, SLOTS[i]), files(s, SLOTS[j])
                if not fa or not fb:
                    continue
                best = None
                for A in grab(fa[0], 6):
                    for B in grab(fb[0], 6):
                        al = align(A, B)
                        if al is None:
                            continue
                        st = analyse(A, al[0], al[1])
                        if st and (best is None or al[2] > best[0]):
                            best = (al[2], st)
                key = '{}|{}-{}'.format(s, SLOTS[i], SLOTS[j])
                if best:
                    res[key] = dict(best[1], inliers=best[0])
                    print('{:26s} 集中度{:5.2f} 阴影占{:4.0f}% 高光占{:4.0f}%'
                          ' RMSE{:5.1f} 内点{:4d}'
                          .format(key, best[1]['conc'], best[1]['sh_frac'] * 100,
                                  best[1]['sp_frac'] * 100, best[1]['rmse'],
                                  best[0]), flush=True)
                else:
                    print('{:26s} 对不上'.format(key), flush=True)
    if res:
        cs = [v['conc'] for v in res.values()]
        sh = [v['sh_frac'] for v in res.values()]
        sp = [v['sp_frac'] for v in res.values()]
        j = dict(n=len(res), conc_mean=float(np.mean(cs)),
                 conc_min=float(np.min(cs)),
                 sh_mean=float(np.mean(sh)), sp_mean=float(np.mean(sp)))
        j['S1_pass'] = bool(j['conc_mean'] > 2.0)
        j['S2_pass'] = bool(j['sh_mean'] > j['sp_mean'])
        print('\n判据 S1 集中度均值 {:.2f} (>2) => {}'
              .format(j['conc_mean'], j['S1_pass']))
        print('判据 S2 阴影 {:.1%} vs 高光 {:.1%} => {}'
              .format(j['sh_mean'], j['sp_mean'], j['S2_pass']))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(dict(pairs=res, judge=j), open(out, 'w'), indent=1)
        print('已写出', out)


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else 'results/shadow_probe.json')
