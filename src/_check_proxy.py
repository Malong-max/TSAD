"""量化"高斯侧代理"与"真相机移动"的差异，并定位原因。

背景：官方光栅化器对相机矩阵不可微，所以我把 se3 增量搬到高斯一侧（A/b 变换）
才拿到梯度。但自检 C 里两条路径的 PSNR 差了 0.17dB，说明代理不精确。

怀疑：高斯被旋转后，协方差跟着转了，但球谔函数(SH)系数没转 —— 视角相关颜色不一致。
若如此，优化器可能靠"钻 SH 不一致的空子"涨 PSNR，而不是真的对齐位姿，
那么所有增益数字都是虚的，必须改成"代理求梯度、真相机算指标"。

本脚本分三步：
  1 纯平移增量（不含旋转）：若两路一致 => 平移路径没问题
  2 纯旋转增量：若此时才出现偏差 => 坐实 SH 未旋转
  3 把 SH degree 降到 0（各向同性颜色）重测纯旋转：若偏差消失 => 确证是 SH
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from se3_testopt import _props, cull, psnr_t, render_with, se3_exp, setup

M = 'output/po_on_r0.5b'


def cam_side(cam, g, pipe, bg, dR, dt):
    """真相机移动：W2C' = dT @ W2C。精确，但不可微。"""
    W2C = cam.world_view_transform.transpose(0, 1).detach().clone()
    dT = torch.eye(4, device='cuda')
    dT[:3, :3], dT[:3, 3] = dR, dt
    w = (dT @ W2C).transpose(0, 1).contiguous()

    class W:
        def __getattr__(s, k):
            return getattr(cam, k)
        world_view_transform = w
        full_proj_transform = (w.unsqueeze(0)
                               .bmm(cam.projection_matrix.unsqueeze(0))
                               .squeeze(0))
        camera_center = w.inverse()[3, :3]
    with torch.no_grad():
        return render_with(W(), g, pipe, bg).clamp(0, 1)


def compare(tag, cam, g, pipe, bg, p):
    dR, dt = se3_exp(p)
    with torch.no_grad():
        a = render_with(cam, g, pipe, bg, dR, dt).clamp(0, 1)
    b = cam_side(cam, g, pipe, bg, dR, dt)
    gt = cam.original_image.cuda().clamp(0, 1)
    c = 40
    print('  {:22s} MAE {:.3e}  代理PSNR {:.4f}  真相机PSNR {:.4f}  差 {:+.4f}'
          .format(tag, (a - b).abs().mean().item(),
                  psnr_t(a[:, c:-c, c:-c], gt[:, c:-c, c:-c]),
                  psnr_t(b[:, c:-c, c:-c], gt[:, c:-c, c:-c]),
                  psnr_t(a[:, c:-c, c:-c], gt[:, c:-c, c:-c])
                  - psnr_t(b[:, c:-c, c:-c], gt[:, c:-c, c:-c])))


def main():
    g, cams, pipe = setup(M)
    _props(type(g))
    bg = torch.zeros(3, device='cuda')
    cam = cams[0]
    T = lambda *v: torch.tensor(v, device='cuda', dtype=torch.float32)

    print('== 1 纯平移 ==')
    compare('t=(0.01,0,0)', cam, g, pipe, bg, T(0, 0, 0, .01, 0, 0))
    compare('t=(0.01,-.008,.006)', cam, g, pipe, bg, T(0, 0, 0, .01, -.008, .006))

    print('== 2 纯旋转 ==')
    compare('w=(0.0015,0,0)', cam, g, pipe, bg, T(.0015, 0, 0, 0, 0, 0))
    compare('w=(.0015,-.001,.0008)', cam, g, pipe, bg, T(.0015, -.001, .0008, 0, 0, 0))

    print('== 3 同样纯旋转，SH 降为 0 阶（颜色各向同性）==')
    old = g.active_sh_degree
    g.active_sh_degree = 0
    compare('w=(.0015,-.001,.0008)', cam, g, pipe, bg, T(.0015, -.001, .0008, 0, 0, 0))
    g.active_sh_degree = old

    # 平移也偏 => 不可能是 SH（平移不改变 SH 方向）。重新推导后发现代码里的
    # A=R^T dR^T R、b=R^T(dR^T(t-dt))-R^T t 实现的是**逆增量** dT^{-1}。
    # 若下面 proxy(p) 与 cam_side(-p) 一致，则代理是精确的，只差一个符号约定。
    print('== 4 符号假设：proxy(p) 是否等于 cam_side(-p) ==')
    for tag, p in [('纯平移', T(0, 0, 0, .01, -.008, .006)),
                   ('纯旋转', T(.0015, -.001, .0008, 0, 0, 0)),
                   ('旋转+平移', T(.0015, -.001, .0008, .01, -.008, .006))]:
        dR, dt = se3_exp(p)
        with torch.no_grad():
            a = render_with(cam, g, pipe, bg, dR, dt).clamp(0, 1)
        iR, it = se3_exp(-p)
        b = cam_side(cam, g, pipe, bg, iR, it)
        print('  {:10s} MAE {:.3e}  dPSNR {:.2f}'
              .format(tag, (a - b).abs().mean().item(), psnr_t(a, b)))


if __name__ == '__main__':
    main()
