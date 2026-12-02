"""E2 自检的离线版：不需要 3DGS 场景，只验证区域统计退化到全图时
是否等于官方整图值。在 12GB 机器上白跑之前先在本机确认分解没写错。

用两张真实图（有细结构的那种）而不是随机噪声：随机噪声上 LPIPS 的
各层响应近似均匀，上采样误差会被掩盖，测不出边界效应。
"""
import os
import sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import thin_perc as TP  # noqa: E402


def load(path, size=256):
    import cv2
    im = cv2.imread(path)
    if im is None:
        return None
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    y, x = (h - size) // 2, (w - size) // 2
    im = im[max(y, 0):max(y, 0) + size, max(x, 0):max(x, 0) + size]
    t = torch.from_numpy(im.copy()).permute(2, 0, 1).float().div(255.)
    return t.unsqueeze(0)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cands = []
    for root, _, fs in os.walk(os.path.join(os.path.dirname(_HERE), 'data',
                                            'm360', 'bicycle', 'images_4')):
        for f in sorted(fs)[:2]:
            cands.append(os.path.join(root, f))
    if len(cands) < 2:
        print('找不到两张图做自检'); return
    a, b = load(cands[0]), load(cands[1])
    if a is None or b is None:
        print('读图失败'); return
    a, b = a.to(dev), b.to(dev)
    # 构造"略有差异"的一对：b 作为扰动源按小权重混入，模拟渲染误差
    pred = (a * 0.9 + b * 0.1).clamp(0, 1)

    full = torch.ones(a.shape[-2:], dtype=torch.bool, device=dev)
    smap = TP.ssim_map(a, pred)
    s_reg = TP.region_mean(smap, full)
    s_off = TP.official_ssim(a, pred)
    print('SSIM  区域退化 %.6f   官方 %.6f   差 %.2e  %s'
          % (s_reg, s_off, abs(s_reg - s_off),
             'PASS' if abs(s_reg - s_off) <= 1e-3 else 'FAIL'))

    lp = TP.SpatialLPIPS('vgg', dev)
    lmap = lp.maps(a, pred)
    l_reg = TP.region_mean(lmap, full)
    l_off = TP.official_lpips(a, pred, 'vgg')
    print('LPIPS 区域退化 %.6f   官方 %.6f   差 %.2e  %s'
          % (l_reg, l_off, abs(l_reg - l_off),
             'PASS' if abs(l_reg - l_off) <= 1e-2 else 'FAIL'))

    # 判别力这一侧也要能动：掩膜取差异最大的 5% 像素，LPIPS 必须明显更大，
    # 否则说明 map 的空间定位是平的，区域限定不会有任何分辨力
    d = ((a - pred) ** 2).mean(1)[0]
    thr = torch.quantile(d.flatten().float(), 0.95)
    hot = d >= thr
    print('热区 5%%  SSIM %.6f  LPIPS %.6f   (全图 %.6f / %.6f)'
          % (TP.region_mean(smap, hot), TP.region_mean(lmap, hot),
             s_reg, l_reg))


if __name__ == '__main__':
    main()
