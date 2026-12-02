"""thin_align 的前置自检。跑方法之前必须全过。

为什么要这一步：瑞利商形式是我自己定的，不是抄来的，必须先证明它
真的在做"对齐"而不是别的事。四项（跑前写死）：
  C1 cov2d 方向正确：已知朝向的针状高斯，投影主轴角须对上解析值
  C2 损失单调：主轴与 t 夹角 0->90 度，损失须单调上升，且各向同性处 ≈0.5
  C3 梯度方向正确：对偏离的高斯做一步梯度下降，夹角须变小
  C4 量化无害：uint8 角度量化前后损失差须 < 1e-3
另加 C5 阴性：随机方向模式在各向同性高斯上损失 ≈0.5（无信息时不偏）
"""
import os
import sys
import json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'gaussian-splatting'))
import thin_align as TA

OUT = os.path.join(ROOT, 'results', 'align_sanity.json')


class FakeCam:
    """正对 -Z 看的针孔相机（OpenCV 约定，与 3DGS 的 world_view 一致）。

    square=True 时 fx==fy（真实数据的情形：COLMAP 方形像素下
    W/(2tan(fovx/2)) == H/(2tan(fovy/2))）。
    square=False 刻意造 fx!=fy，用来验证解析公式而非恒等式。
    """

    def __init__(self, W=800, H=600, fov=1.0, dist=5.0, square=True):
        self.image_width, self.image_height = W, H
        self.FoVx = fov
        if square:
            # 由 fx==fy 反解 fovy
            fx = W / (2.0 * np.tan(fov * 0.5))
            self.FoVy = float(2.0 * np.arctan(H / (2.0 * fx)))
        else:
            self.FoVy = fov
        m = torch.eye(4, dtype=torch.float32)
        m[3, 2] = dist                       # 相机在 -Z 侧，物体在前方
        self.world_view_transform = m.cuda()

    def fxfy(self):
        return (self.image_width / (2.0 * np.tan(self.FoVx * 0.5)),
                self.image_height / (2.0 * np.tan(self.FoVy * 0.5)))


def q_from_axis(axis, angle):
    ax = np.asarray(axis, np.float64)
    ax = ax / np.linalg.norm(ax)
    s = np.sin(angle / 2.0)
    return torch.tensor([[np.cos(angle / 2.0), ax[0] * s, ax[1] * s,
                          ax[2] * s]], dtype=torch.float32).cuda()


def principal_angle(a, b, c):
    """2x2 协方差主轴角，落在 [0,pi)。只在自检里用，方法本体不用它。"""
    th = 0.5 * torch.atan2(2.0 * b, a - c)
    return float(torch.remainder(th, np.pi))


def make_gauss(axis_rot_deg, aniso=20.0):
    """在 XY 平面内旋转 axis_rot_deg 的针状高斯，长轴初始沿世界 X。"""
    xyz = torch.zeros(1, 3).cuda()
    sc = torch.tensor([[aniso, 1.0, 1.0]]).cuda() * 0.01
    rq = q_from_axis([0, 0, 1], np.deg2rad(axis_rot_deg))
    return xyz, sc, rq


def c1_direction():
    """方形像素下须恒等；非方形下须对上解析式 atan2(fy*sin, fx*cos)。

    第一版自检在这里判 FAIL（45 度处偏 8.17 度），原因是期望值写成了恒等。
    fx!=fy 时投影会把方向压过去，36.83 度正是 atan(fy/fx) 的结果，
    即 cov2d 当时就是对的。两种相机都测，避免再把几何效应当 bug。
    """
    out = {}
    for tag, sq in (('square', True), ('nonsquare', False)):
        cam = FakeCam(square=sq)
        fx, fy = cam.fxfy()
        rows = []
        for deg in (0.0, 30.0, 45.0, 60.0, 90.0):
            xyz, sc, rq = make_gauss(deg)
            a, b, c, tz, u, v = TA.cov2d(xyz, sc, rq, cam)
            got = np.rad2deg(principal_angle(a[0], b[0], c[0]))
            r = np.deg2rad(deg)
            exp = np.rad2deg(np.mod(
                np.arctan2(fy * np.sin(r), fx * np.cos(r)), np.pi))
            rows.append(dict(set_deg=deg, got_deg=round(got, 4),
                             exp_deg=round(float(exp), 4),
                             err=round(float(abs((got - exp + 90) % 180 - 90)),
                                       4)))
        err = max(r['err'] for r in rows)
        out[tag] = dict(fx=round(fx, 2), fy=round(fy, 2), rows=rows,
                        max_err_deg=round(err, 4))
    out['passed'] = bool(max(out[t]['max_err_deg']
                             for t in ('square', 'nonsquare')) < 0.05)
    return out


def _loss_at(cam, deg_g, deg_t, aniso=20.0):
    """直接用瑞利商算一个高斯的损失，绕开 align_loss 的掩膜查表。"""
    xyz, sc, rq = make_gauss(deg_g, aniso=aniso)
    a, b, c, _, _, _ = TA.cov2d(xyz, sc, rq, cam)
    ang = torch.tensor(np.deg2rad(deg_t), dtype=torch.float32).cuda()
    tx, ty = torch.cos(ang), torch.sin(ang)
    num = tx * tx * a[0] + 2.0 * tx * ty * b[0] + ty * ty * c[0]
    return 1.0 - num / (a[0] + c[0] + TA.EPS)


def c2_monotone():
    """夹角 0->90 度损失须单调上升；各向同性须给 0.5（方形像素下）。

    第一版 iso 判 FAIL（0.36）同样是 fx!=fy：屏幕上的"各向同性"要求
    fx==fy，否则 a/(a+c)=fx^2/(fx^2+fy^2)。真实数据像素是方的，
    故主检用 square，并把非方形下的解析期望一起算出来对账。
    """
    cam = FakeCam(square=True)
    ls = [float(_loss_at(cam, d, 0.0)) for d in (0, 15, 30, 45, 60, 75, 90)]
    iso = float(_loss_at(cam, 0.0, 0.0, aniso=1.0))
    ns = FakeCam(square=False)
    fx, fy = ns.fxfy()
    iso_ns = float(_loss_at(ns, 0.0, 0.0, aniso=1.0))
    exp_ns = fy * fy / (fx * fx + fy * fy)
    mono = all(ls[i] < ls[i + 1] for i in range(len(ls) - 1))
    return dict(losses=[round(x, 5) for x in ls],
                iso_loss=round(iso, 5), aligned=round(ls[0], 5),
                orthogonal=round(ls[-1], 5),
                iso_nonsquare=round(iso_ns, 5),
                iso_nonsquare_exp=round(float(exp_ns), 5),
                passed=bool(mono and ls[0] < 0.01 and ls[-1] > 0.95
                            and abs(iso - 0.5) < 0.01
                            and abs(iso_ns - exp_ns) < 1e-4))


def c3_gradient():
    """小步长梯度下降须把夹角推向 0。

    第一版用步长 2.0 判 FAIL：四元数量级为 1 而梯度范数 0.8~1.9，
    单步直接走出线性邻域（20 度被甩到 81.97 度）。改为 lr=0.01 并连走
    20 步，同时记录损失是否单调下降 —— 后者才是"方向对不对"的判据，
    夹角只是它的可读表述。
    """
    cam = FakeCam()
    rows = []
    for d0 in (20.0, 45.0, 70.0):
        xyz = torch.zeros(1, 3).cuda()
        sc = torch.tensor([[20.0, 1.0, 1.0]]).cuda() * 0.01
        rq = q_from_axis([0, 0, 1], np.deg2rad(d0)).requires_grad_()
        ls, g0 = [], None
        for _ in range(20):
            a, b, c, _, _, _ = TA.cov2d(xyz, sc, rq, cam)
            loss = 1.0 - a[0] / (a[0] + c[0] + TA.EPS)  # t 沿 u 轴 => 取 a
            ls.append(float(loss))
            if rq.grad is not None:
                rq.grad.zero_()
            loss.backward()
            if g0 is None:
                g0 = float(rq.grad.norm())
            with torch.no_grad():
                nq = rq - 0.01 * rq.grad
                nq = nq / nq.norm()
            rq = nq.detach().requires_grad_()
        a2, b2, c2, _, _, _ = TA.cov2d(xyz, sc, rq.detach(), cam)
        d1 = abs((np.rad2deg(principal_angle(a2[0], b2[0], c2[0])) + 90)
                 % 180 - 90)
        rows.append(dict(start_deg=d0, after_deg=round(float(d1), 3),
                         loss_first=round(ls[0], 6),
                         loss_last=round(ls[-1], 6),
                         grad_norm0=round(g0, 6),
                         mono=bool(all(ls[i] >= ls[i + 1] - 1e-9
                                       for i in range(len(ls) - 1))),
                         improved=bool(d1 < d0)))
    return dict(rows=rows,
                passed=bool(all(r['improved'] and r['mono']
                                and r['grad_norm0'] > 1e-9 for r in rows)))


def c4_quant():
    """uint16 量化（QN=65535，步长 0.0027 度）的损失偏差须 < 1e-4。

    第一版用 uint8（步长 0.70 度）实测 4.0e-3，与 M2 要测的 swell
    变化量 0.04 比不够干净，故把 thin_align 的量化改成 uint16。
    """
    cam = FakeCam()
    worst = 0.0
    for deg in np.arange(0.0, 90.0, 3.0):
        exact = float(_loss_at(cam, 30.0, float(deg)))
        q = np.rint(np.deg2rad(deg) / np.pi * TA.QN)
        qdeg = float(q) / TA.QN * 180.0
        worst = max(worst, abs(exact - float(_loss_at(cam, 30.0, qdeg))))
    return dict(max_abs_diff=float('%.3g' % worst), QN=TA.QN,
                passed=bool(worst < 1e-4))


def c5_random():
    """阴性：方向随机且高斯各向同性时，损失均值须落在 0.5（无偏）。"""
    cam = FakeCam(square=True)
    rng = np.random.default_rng(0)
    v = [float(_loss_at(cam, 0.0, float(d), aniso=1.0))
         for d in rng.uniform(0, 180, 200)]
    mu = float(np.mean(v))
    return dict(mean=round(mu, 5), sd=round(float(np.std(v)), 5),
                passed=bool(abs(mu - 0.5) < 0.02))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    if not torch.cuda.is_available():
        print('需要 CUDA（build_rotation 在 GPU 上）')
        return
    res = dict(C1_direction=c1_direction(), C2_monotone=c2_monotone(),
               C3_gradient=c3_gradient(), C4_quant=c4_quant(),
               C5_random=c5_random())
    for k, v in res.items():
        print('%-14s %s' % (k, 'PASS' if v['passed'] else 'FAIL'))
        for kk, vv in v.items():
            if kk != 'passed':
                print('    %s = %s' % (kk, vv))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), indent=1,
              ensure_ascii=False)
    print('\n全部通过:', all(v['passed'] for v in res.values()))
    print('落盘:', OUT)


if __name__ == '__main__':
    main()
