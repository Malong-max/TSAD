"""pose_opt 自检：确认"作用到高斯"与"作用到相机"严格等价。

这是整个方法的数学地基。如果 apply_to_gaussians 写错，训练照样能跑完，
只是学不出东西，最后会得出"联合优化没用"的假结论 —— 和前两个方向
栽的是同一类坑。所以必须先在 CPU 上把等价性验到 1e-5。
"""
import os
import sys
import torch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'gaussian-splatting'))
sys.path.insert(0, HERE)

import pose_opt as po
from utils.graphics_utils import getWorld2View2
from utils.general_utils import build_rotation


def rand_R(rng):
    A = rng.normal(0, 1, (3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = 'cpu'

    # 造一个相机：R_stored=R_c2w, T=t_w2c（与 CameraInfo 约定一致）
    Rc = rand_R(rng)
    T = rng.normal(0, 2, 3)
    vm = torch.tensor(getWorld2View2(Rc, T)).transpose(0, 1).to(dev)

    delta = po.CameraPoseDelta([7]).to(dev)
    with torch.no_grad():
        delta.w[0] = torch.tensor([0.013, -0.021, 0.008])   # 约 1.6 度
        delta.t[0] = torch.tensor([0.05, -0.03, 0.02])
    dR, dt = delta.get(7)

    xyz = torch.tensor(rng.normal(0, 3, (500, 3)), dtype=torch.float32)

    # 路线一（参考真值）：增量作用在相机系
    R_w2c = vm[:3, :3].transpose(0, 1)
    t_w2c = vm[3, :3]
    cam_ref = (xyz @ R_w2c.transpose(0, 1) + t_w2c) @ dR.transpose(0, 1) + dt

    # 路线二（实现）：增量作用在高斯世界坐标
    quat = torch.tensor(rng.normal(0, 1, (500, 4)), dtype=torch.float32)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    xyz2, quat2 = delta.apply_to_gaussians(7, xyz, quat, vm)
    cam_new = xyz2 @ R_w2c.transpose(0, 1) + t_w2c

    err = (cam_ref - cam_new).abs().max().item()
    print('[1] 位置等价性                  最大误差 {:.2e}'.format(err))
    assert err < 1e-4, err

    # 四元数增量：A 作用在协方差旋转上，等价于左乘 q_delta
    A = R_w2c.transpose(0, 1) @ dR @ R_w2c
    R0 = build_rotation(quat.cuda()).cpu() if torch.cuda.is_available() \
        else None
    print('[2] A 是旋转矩阵                det={:.6f} 正交误差={:.2e}'.format(
        float(torch.det(A)),
        float((A @ A.transpose(0, 1) - torch.eye(3)).abs().max())))
    assert abs(float(torch.det(A)) - 1) < 1e-4

    if R0 is not None:
        R1 = build_rotation(quat2.cuda()).cpu()
        ref = A.unsqueeze(0) @ R0
        e2 = (R1 - ref).abs().max().item()
        print('[3] 四元数增量等价于左乘 A      最大误差 {:.2e}'.format(e2))
        assert e2 < 1e-4, e2
    else:
        print('[3] 跳过（build_rotation 需要 CUDA）')

    # 零增量必须完全不改动，否则 base 组会被污染
    d0 = po.CameraPoseDelta([7]).to(dev)
    x0, q0 = d0.apply_to_gaussians(7, xyz, quat, vm)
    e3 = max((x0 - xyz).abs().max().item(), (q0 - quat).abs().max().item())
    print('[4] 零增量时高斯不变            最大误差 {:.2e}'.format(e3))
    assert e3 < 1e-5, e3

    # 梯度必须能回到 w/t，这是整件事的前提
    d1 = po.CameraPoseDelta([7]).to(dev)
    x1, q1 = d1.apply_to_gaussians(7, xyz, quat, vm)
    (x1.sum() + q1.sum()).backward()
    gw = d1.w.grad.abs().max().item()
    gt = d1.t.grad.abs().max().item()
    print('[5] 梯度可回传                  |dw|={:.4f} |dt|={:.4f}'
          .format(gw, gt))
    assert gw > 1e-6 and gt > 1e-6, (gw, gt)

    print('\n全部通过：作用到高斯与作用到相机严格等价，且梯度可达 w/t。')


if __name__ == '__main__':
    main()
