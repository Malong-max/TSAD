"""统计尺度下限实际抬起了多少高斯，判断机制 A 失效的原因。

机制 A（pa_floor, tau=0.05）实测 PSNR 21.543 < 对照 21.691，三个指标同向变差。
两种可能，决定下一步完全不同：
  - 只抬起极少数高斯却掉 0.15 dB -> 抬起的恰是关键细节，机制方向错，弃掉
  - 抬起了很大比例的高斯        -> tau 过大，降到 0.01~0.02 再试一次

用真实训练相机的深度算，不用"到场景中心距离"近似 —— 下限对深度是线性的，
近似会系统性偏差。

## 用法（12GB 机器）

  python src/floor_hit.py -s data/tandt/truck -m output/pose_s0_r0 --eval -r 1
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)


def parse():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--eps_rot', type=float, default=0.1164)
    ap.add_argument('--eps_t_ratio', type=float, default=0.00185)
    ap.add_argument('--radius', type=float, default=5.847915)
    ap.add_argument('--taus', default='0.005,0.01,0.02,0.05,0.1')
    ap.add_argument('--load_iter', type=int, default=30000)
    ap.add_argument('--quiet', action='store_true')
    known, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def main():
    cfg = parse()
    os.chdir(REPO)
    import math
    import torch
    import numpy as np
    from argparse import ArgumentParser
    from arguments import ModelParams
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    import pose_aware as pa

    parser = ArgumentParser()
    lp = ModelParams(parser)
    args = parser.parse_args(sys.argv[1:])
    dataset = lp.extract(args)

    g = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, g, load_iteration=cfg.load_iter, shuffle=False)
    cams = scene.getTrainCameras()
    xyz = g.get_xyz.detach()
    sc = g.get_scaling.detach()
    mn = sc.min(dim=1).values
    er = math.radians(cfg.eps_rot)
    et = cfg.eps_t_ratio * cfg.radius
    print('[floor_hit] {} 个高斯，{} 个训练相机，eps_rot={:.3e} eps_t={:.5f}'
          .format(xyz.shape[0], len(cams), er, et))
    q = np.percentile(mn.cpu().numpy(), [10, 25, 50, 75, 90])
    print('[floor_hit] 最小轴分位 p10..p90: ' +
          ' '.join('{:.5f}'.format(x) for x in q))

    # 每个高斯在"能看到它的相机"里取最小深度：下限对深度线性，最小深度给出
    # 最松的下限。用平均深度会高估下限（远处相机拉高均值）。
    zmin = None
    for c in cams:
        z = pa.depth_of(xyz, c.world_view_transform).clamp_min(0.01)
        zmin = z if zmin is None else torch.minimum(zmin, z)
    print('[floor_hit] 最小深度分位: ' + ' '.join(
        '{:.2f}'.format(x) for x in
        np.percentile(zmin.cpu().numpy(), [10, 50, 90])))

    print('\n{:>8} {:>12} {:>14} {:>14}'.format(
        'tau', '下限中位', '被抬起比例', '抬升倍数中位'))
    for t in [float(x) for x in cfg.taus.split(',')]:
        fl = t * zmin * torch.sqrt(torch.tensor(er * er, device=zmin.device)
                                   + (et / zmin) ** 2)
        hit = fl > mn
        frac = float(hit.float().mean())
        ratio = float((fl[hit] / mn[hit]).median()) if frac > 0 else 1.0
        print('{:>8.3f} {:>12.5f} {:>13.1f}% {:>14.2f}'.format(
            t, float(fl.median()), 100 * frac, ratio))


if __name__ == '__main__':
    main()
