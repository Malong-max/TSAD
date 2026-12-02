"""se3_testopt 的三项前置自检。任何一项不过，后面的结果都不能信。

A 子集渲染 vs 全量渲染：裁剪必须不改变结果（dPSNR 应 > 80dB）
B 子集下梯度是否仍回传到 se3（6 个分量都要非零）
C 已知位姿回收：注入一个真实 se3，看优化器能否找回来
   —— 这是唯一能证明"优化器真的在优化位姿"的实验。
      如果注入 0.1deg 后恢复不到原始 PSNR，那么真实数据上的任何增益
      都可能只是过拟合噪声，不能当作位姿对齐。
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from se3_testopt import (MovedCam, Subset, _props, cull, optimize_view, psnr_t,
                         render_with, se3_exp, setup)

M = 'output/po_on_r0.5b'


def main():
    global M
    if len(sys.argv) > 1:
        M = 'output/' + sys.argv[1]
    print('模型', M)
    g, cams, pipe = setup(M)
    _props(type(g))
    bg = torch.zeros(3, device='cuda')
    cam = cams[0]
    c = 40

    with torch.no_grad():
        full = render_with(cam, g, pipe, bg).clamp(0, 1)
    n_all = g.get_xyz.shape[0]

    print('== A 子集渲染保真 ==')
    for mar in (80.0, 200.0):
        idx = cull(cam, g, mar)
        with Subset(g, idx), torch.no_grad():
            sub = render_with(cam, g, pipe, bg).clamp(0, 1)
        mae = (sub - full).abs().mean().item()
        print('  margin={:5.0f} 保留 {}/{} ({:.1%}) MAE {:.3e} dPSNR {:.2f}'
              .format(mar, idx.numel(), n_all, idx.numel() / n_all, mae,
                      psnr_t(sub, full)))

    idx = cull(cam, g, 200.0)
    print('== B 子集下梯度回传 ==')
    with Subset(g, idx):
        se3 = torch.zeros(6, device='cuda', requires_grad=True)
        dR, dt = se3_exp(se3)
        im = render_with(cam, g, pipe, bg, dR, dt)
        gt = cam.original_image.cuda().clamp(0, 1)
        torch.abs(im[:, c:-c, c:-c] - gt[:, c:-c, c:-c]).mean().backward()
    gr = se3.grad
    print('  grad =', None if gr is None else
          ['{:+.3e}'.format(x) for x in gr.tolist()])
    print('  norm = {:.4f}  非零分量 {}/6'
          .format(float(gr.norm()), int((gr != 0).sum())))

    print('== C 已知位姿回收 ==')
    # 注入一个已知 se3 当作"相机自带的位姿误差"，看优化能否把 PSNR 拉回原始水平。
    # 注意：污染用 MovedCam（真实相机移动），优化内部指标也走 MovedCam，
    # 两边口径一致；高斯侧代理只负责给梯度。
    gt = cam.original_image.cuda().clamp(0, 1)
    inj = torch.tensor([0.0015, -0.0010, 0.0008, 0.010, -0.008, 0.006],
                       device='cuda')
    with Subset(g, idx):
        with torch.no_grad():
            p_ok = psnr_t(render_with(cam, g, pipe, bg)
                          .clamp(0, 1)[:, c:-c, c:-c], gt[:, c:-c, c:-c])
        bad = MovedCam(cam, *se3_exp(inj))
        with torch.no_grad():
            p_bad = psnr_t(render_with(bad, g, pipe, bg)
                           .clamp(0, 1)[:, c:-c, c:-c], gt[:, c:-c, c:-c])
        print('  原始 {:.4f} dB -> 注入后 {:.4f} dB (掉 {:.4f})'
              .format(p_ok, p_bad, p_ok - p_bad))
        r = optimize_view(bad, g, pipe, bg, iters=300, lr=1e-4, crop=c)
    print('  优化 {:.4f} -> {:.4f} ({:+.4f})  恢复了 {:.1%}'
          .format(r['before'], r['after'], r['gain'],
                  (r['after'] - r['before']) / max(p_ok - r['before'], 1e-9)))
    print('  距原始还差 {:.4f} dB（应接近 0，且不该为负）'
          .format(p_ok - r['after']))
    print('  找回的增量 rot={:.4f}deg trans={:.4f}（注入 rot={:.4f}deg trans={:.4f}）'
          .format(r['rot_deg'], r['trans'],
                  float(inj[:3].norm() * 180 / np.pi), float(inj[3:].norm())))

    print('== D 不注入误差，直接从 GT 位姿优化 ==')
    # 关键对照：若 GT 位姿已是该模型的最优，增益应≈0。
    # 干净位姿模型上如果也能涨很多，说明涨幅来自"6DOF 拟合"而非位姿对齐，
    # 整个协议就不成立；干净组≈0 而带噪组明显涨，才是我们要的结论。
    with Subset(g, idx):
        r2 = optimize_view(cam, g, pipe, bg, iters=300, lr=1e-4, crop=c)
    print('  {:.4f} -> {:.4f} ({:+.4f}) rot={:.4f}deg trans={:.4f}'
          .format(r2['before'], r2['after'], r2['gain'], r2['rot_deg'],
                  r2['trans']))


if __name__ == '__main__':
    main()
