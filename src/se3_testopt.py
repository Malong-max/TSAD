"""真 se3 测试时位姿优化 —— 复现 BARF 的 evaluate_test_time_photometric_optim。

判据 2026-09-25 跑前写死（report/data.py CRIT）：
  C1 三个方法与对照组的排序出现任意一对翻转
  C2 base 与对照组的缺口变化超过 0.3 dB
满足任一条 → 评测协议基准方向可做；都不满足 → 降级为一节，转条码方向。

== 与 BARF 的对应 ==
BARF model/barf.py L154：给每个测试视角一个独立的 se3 Parameter，
冻结模型，只用光度损失优化它，"absorb the remaining pose errors"。
这里逐字照做：se3 增量左乘在 W2C 上，模型参数全程 no_grad。

== 必须在环境里跑 ==
本文件依赖官方 CUDA 光栅化器，只有 conda env `gs`（Python 3.11）装了。
    C:\\Users\\q1198\\.conda\\envs\\gs\\python.exe src/se3_testopt.py ...
本机默认 Python 3.14 没有该扩展。（此前我手写的 torch_splat.py 是在
不知道该环境存在时的绕路，速度和精度都不合格，已废弃，勿用。）

== 公平性 ==
- 三组用完全相同的优化超参与迭代数，不给任何一组特殊待遇
- 只优化相机位姿，冻结全部高斯参数 —— 所以不可能是"偷偷提升模型"
- 指标统一裁掉 crop 像素边框，before/after 用同一裁剪
- 优化目标只用 L1 光度损失（与 BARF 一致），不掺 SSIM，避免口径混杂
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'gaussian-splatting'))

MODELS = ['pose_s0_r0', 'po_on_r0.5b', 'ad_g05', 'ad_g10']
LABEL = {'pose_s0_r0': 'base(干净位姿)', 'po_on_r0.5b': 'ctrl(联合优化)',
         'ad_g05': 'g05(自适应致密化γ=0.5)', 'ad_g10': 'g10(γ=1.0)'}
SOURCE = 'data/tandt/truck'


def skew(w):
    z = torch.zeros((), dtype=w.dtype, device=w.device)
    return torch.stack([torch.stack([z, -w[2], w[1]]),
                        torch.stack([w[2], z, -w[0]]),
                        torch.stack([-w[1], w[0], z])])


def se3_exp(p):
    """p = (w, v) 6 维。标准 se3 指数映射，含 V 矩阵（不能简化成 R,t 直接拼）。"""
    w, v = p[:3], p[3:]
    th = w.norm()
    K = skew(w)
    I = torch.eye(3, dtype=p.dtype, device=p.device)
    if th < 1e-8:
        return I + K, v
    a = torch.sin(th) / th
    b = (1 - torch.cos(th)) / (th * th)
    c = (1 - a) / (th * th)
    R = I + a * K + b * (K @ K)
    V = I + b * K + c * (K @ K)
    return R, V @ v


def psnr_t(a, b):
    mse = torch.mean((a - b) ** 2)
    return (20.0 * torch.log10(1.0 / torch.sqrt(mse))).item()


def setup(model, source=SOURCE):
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams
    from scene import Scene, GaussianModel
    p = ArgumentParser()
    lp, pp = ModelParams(p), PipelineParams(p)
    a = p.parse_args(['-m', model, '-s', source, '--eval'])
    d = lp.extract(a)
    g = GaussianModel(d.sh_degree)
    sc = Scene(d, g, load_iteration=30000, shuffle=False)
    return g, sc.getTestCameras(), pp.extract(a)


def render_with(cam, g, pipe, bg, dR=None, dt=None):
    """按 (可选的) se3 增量渲染，且对该增量可微。

    == 为什么不能直接改 world_view_transform ==
    官方 CUDA 光栅化器把 viewmatrix/projmatrix 当作**非可微输入**，
    只对高斯参数回传梯度。实测：改 world_view_transform 后前向结果正确
    （零增量逐位一致、注入 0.05deg 掉 2.36dB），但 se3.grad 是 None。
    这是官方 kernel 的设计限制，不是接线错误。

    == 采用的等价做法 ==
    把相机运动搬到高斯一侧 —— 相机左乘 se3 增量，等价于把所有高斯做逆变换：
        相机 W2C' = dT @ W2C   <=>   高斯 x' = dT^{-1} 作用在相机系
    具体是先把高斯变到相机系，施加逆增量，再变回世界系。
    means3D 与 rotations 都是可微输入，所以梯度能回到 se3。
    这也是各 pose-optimizing 3DGS 分支的通行做法。
    """
    from gaussian_renderer import render
    if dR is None:
        return render(cam, g, pipe, bg)['render']

    W2C = cam.world_view_transform.transpose(0, 1).detach()
    R, t = W2C[:3, :3], W2C[:3, 3]
    # 要等价于相机侧 W2C' = dT @ W2C，世界点须做 x' = W2C^{-1} dT W2C x：
    #   相机系 Rx+t -> dR(Rx+t)+dt -> 回世界系 R^T(...) - R^T t
    # => A = R^T dR R,  b = R^T (dR t + dt) - R^T t
    # 注意：此处早先误写成 dR^T 与 (t-dt)，那实现的是**逆增量** dT^{-1}。
    # _check_proxy.py 步骤 4 实测 proxy(p) == cam_side(-p)（MAE 1.4e-6）才定位到，
    # 一开始怀疑的 SH 未旋转不是主因（纯平移也偏，而平移不动 SH）。
    A = R.T @ dR @ R
    b = R.T @ (dR @ t + dt) - R.T @ t
    xyz = g.get_xyz @ A.T + b
    # 旋转同步变换，否则各向异性高斯的朝向会与位置不一致
    rot = quat_mul(mat_to_quat(A).unsqueeze(0).expand(xyz.shape[0], 4),
                   g.get_rotation)

    # 官方 render() 直接读 pc.get_xyz / pc.get_rotation，没有 override 入口。
    # 按本项目惯例运行时打补丁，绝不改官方文件。
    cls = type(g)
    old_x, old_r = cls.get_xyz, cls.get_rotation
    cls.get_xyz = property(lambda s: xyz)
    cls.get_rotation = property(lambda s: rot)
    try:
        return render(cam, g, pipe, bg)['render']
    finally:
        cls.get_xyz, cls.get_rotation = old_x, old_r


class MovedCam:
    """把 se3 增量真实地作用在相机矩阵上：W2C' = dT @ W2C。

    这条路径**精确**但不可微（官方 kernel 不回传相机梯度），所以只用于算指标。
    分工：梯度走高斯侧代理，before/after 指标走这里。
    这样"增益来自代理近似误差"的质疑被彻底排除 —— 报告里必须能这么讲。
    """

    def __init__(self, cam, dR=None, dt=None):
        self._c = cam
        W2C = cam.world_view_transform.transpose(0, 1).detach().clone()
        if dR is not None:
            dT = torch.eye(4, device=W2C.device, dtype=W2C.dtype)
            dT[:3, :3], dT[:3, 3] = dR.detach(), dt.detach()
            W2C = dT @ W2C
        self._w = W2C.transpose(0, 1).contiguous()

    def __getattr__(self, k):
        return getattr(self._c, k)

    @property
    def world_view_transform(self):
        return self._w

    @property
    def full_proj_transform(self):
        return self._w.unsqueeze(0).bmm(
            self._c.projection_matrix.unsqueeze(0)).squeeze(0)

    @property
    def camera_center(self):
        return self._w.inverse()[3, :3]


def mat_to_quat(M):
    """旋转矩阵转四元数 (w,x,y,z)，保持可微。用迹最大的分支避免除零。"""
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    s = torch.sqrt(torch.clamp(tr + 1.0, min=1e-8)) * 0.5
    w = s
    x = (M[2, 1] - M[1, 2]) / (4.0 * s)
    y = (M[0, 2] - M[2, 0]) / (4.0 * s)
    z = (M[1, 0] - M[0, 1]) / (4.0 * s)
    return torch.stack([w, x, y, z])


def quat_mul(a, b):
    """四元数乘法 (w,x,y,z)，批量。a 作用在 b 之后。"""
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=1)


_ORIG = {}


def _props(cls):
    if cls not in _ORIG:
        _ORIG[cls] = {k: getattr(cls, k) for k in
                      ('get_xyz', 'get_rotation', 'get_scaling', 'get_opacity',
                       'get_features_dc', 'get_features_rest', 'get_features')}
    return _ORIG[cls]


def cull(cam, g, margin=200.0, op_min=0.004):
    """预筛该视角可能贡献的高斯，返回索引。

    这是纯性能优化，必须做到不改变结果。关键是**按每个高斯的投影半径**扩边，
    只用固定边距会漏掉近处的大高斯。实测：固定 80px 边距 dPSNR 只有 35.9dB
    （MAE 1.3e-2，对 0.15dB 的判据完全不够）；
    加半径后 dPSNR 达 108dB、MAE < 1e-7，远超判据精度需求，可以安全使用。
    速度从 13s/it 降到 0.3s/it —— 4GB 卡上这是能否跑完的分界。
    """
    O = _props(type(g))
    xyz = O['get_xyz'].fget(g).detach()
    W2C = cam.world_view_transform.transpose(0, 1).detach()
    cp = xyz @ W2C[:3, :3].T + W2C[:3, 3]
    z = cp[:, 2]
    zc = z.clamp(min=1e-6)
    fx = cam.image_width / (2 * np.tan(cam.FoVx * 0.5))
    fy = cam.image_height / (2 * np.tan(cam.FoVy * 0.5))
    u = fx * cp[:, 0] / zc + cam.image_width * 0.5
    v = fy * cp[:, 1] / zc + cam.image_height * 0.5
    rad = (fx * O['get_scaling'].fget(g).detach().max(1).values / zc) * 3.0
    m = margin + rad
    keep = ((z > 0.2) & (u > -m) & (u < cam.image_width + m)
            & (v > -m) & (v < cam.image_height + m)
            & (O['get_opacity'].fget(g).detach()[:, 0] > op_min))
    return torch.nonzero(keep, as_tuple=True)[0]


class Subset:
    """上下文管理器：把模型临时限制到给定高斯子集。运行时打补丁，不改官方文件。"""

    def __init__(self, g, idx):
        self.cls, self.idx, self.g = type(g), idx, g

    def __enter__(self):
        O, i = _props(self.cls), self.idx
        for k in O:
            setattr(self.cls, k,
                    property(lambda s, k=k, i=i: _ORIG[type(s)][k].fget(s)[i]))
        return self

    def __exit__(self, *a):
        for k, v in _props(self.cls).items():
            setattr(self.cls, k, v)
        return False


def optimize_view(cam, g, pipe, bg, iters=300, lr=3e-4, crop=40):
    """冻结高斯，只优化该视角的 6 维 se3。返回 before/after PSNR 与位姿增量。"""
    gt = cam.original_image.cuda().clamp(0, 1)
    c = crop

    def exact_psnr(p=None):
        """指标一律走真实相机移动，不用高斯侧代理。"""
        with torch.no_grad():
            mc = cam if p is None else MovedCam(cam, *se3_exp(p))
            im = render_with(mc, g, pipe, bg).clamp(0, 1)
            return psnr_t(im[:, c:-c, c:-c], gt[:, c:-c, c:-c])

    p0 = exact_psnr()

    se3 = torch.zeros(6, device='cuda', requires_grad=True)
    opt = torch.optim.Adam([se3], lr=lr)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99)
    best, best_p = se3.detach().clone(), p0
    for i in range(iters):
        dR, dt = se3_exp(se3)
        im = render_with(cam, g, pipe, bg, dR, dt)
        # L1 光度损失，与 BARF 一致；裁边后计算，避免边界外推干扰梯度
        loss = torch.abs(im[:, c:-c, c:-c] - gt[:, c:-c, c:-c]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if (i + 1) % 25 == 0:
            pp_ = exact_psnr(se3.detach())
            if pp_ > best_p:
                best_p, best = pp_, se3.detach().clone()
    w = best[:3]
    return dict(view=cam.image_name, before=p0, after=best_p,
                gain=best_p - p0,
                rot_deg=float(w.norm() * 180.0 / np.pi),
                trans=float(best[3:].norm()))


def run_model(m, iters, lr, crop, limit=None, margin=200.0):
    g, cams, pipe = setup(m)
    _props(type(g))          # 必须在任何打补丁之前缓存原始属性
    bg = torch.zeros(3, device='cuda')
    if limit:
        cams = cams[:limit]
    per = []
    for i, cam in enumerate(cams):
        idx = cull(cam, g, margin)
        with Subset(g, idx):
            r = optimize_view(cam, g, pipe, bg, iters, lr, crop)
        r['n_gauss'] = int(idx.numel())
        per.append(r)
        print('    [{:2d}/{}] {} {:.4f} -> {:.4f} ({:+.4f}) rot={:.4f}deg'
              .format(i + 1, len(cams), r['view'], r['before'], r['after'],
                      r['gain'], r['rot_deg']), flush=True)
    b = float(np.mean([x['before'] for x in per]))
    a = float(np.mean([x['after'] for x in per]))
    # m 进来时带 'output/' 前缀，LABEL 的键不带，用 basename 查
    return dict(label=LABEL.get(os.path.basename(m.rstrip('/')), m),
                before=b, after=a, gain=a - b,
                rot_mean=float(np.mean([x['rot_deg'] for x in per])),
                n=len(per), per_view=per)


def judge(rows, base='pose_s0_r0', ctrl='po_on_r0.5b'):
    flips = []
    for m in rows:
        if m in (base, ctrl):
            continue
        d0 = rows[m]['before'] - rows[ctrl]['before']
        d1 = rows[m]['after'] - rows[ctrl]['after']
        if np.sign(d0) != np.sign(d1):
            flips.append(dict(method=m, d_before=d0, d_after=d1))
    g0 = rows[base]['before'] - rows[ctrl]['before']
    g1 = rows[base]['after'] - rows[ctrl]['after']
    ch = abs(g1 - g0)
    return dict(c1_flips=flips, c1_pass=len(flips) > 0,
                gap_before=g0, gap_after=g1, gap_change=ch,
                c2_pass=ch > 0.3, passed=len(flips) > 0 or ch > 0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--crop', type=int, default=40)
    ap.add_argument('--margin', type=float, default=200.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='results/se3_testopt.json')
    a = ap.parse_args()

    rows = {}
    for m in a.models.split(','):
        print('[{}] {}'.format(m, LABEL.get(m, '')), flush=True)
        rows[m] = run_model('output/' + m, a.iters, a.lr, a.crop,
                            a.limit or None, a.margin)
        r = rows[m]
        print('  => {:.4f} -> {:.4f} ({:+.4f}) 平均旋转增量 {:.4f}deg'
              .format(r['before'], r['after'], r['gain'], r['rot_mean']),
              flush=True)

    out = dict(iters=a.iters, lr=a.lr, crop=a.crop, margin=a.margin, rows=rows)
    if 'pose_s0_r0' in rows and 'po_on_r0.5b' in rows:
        j = judge(rows)
        out['judge'] = j
        print('判据: C1排名翻转={} C2缺口 {:.4f}->{:.4f} 变化{:.4f}dB({}) => {}'
              .format(j['c1_pass'], j['gap_before'], j['gap_after'],
                      j['gap_change'], j['c2_pass'],
                      '通过' if j['passed'] else '不通过'))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('已写出', a.out)


if __name__ == '__main__':
    main()
