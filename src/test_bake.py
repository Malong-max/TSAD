"""验 bake_learned 的几何与 render_pose 施加增量的几何一致。

为什么要专门验：E3 条件是"位姿固定在带噪+已校正的状态重训"。如果 bake 里
R_stored 的转置或 dR 的乘法顺序写反，训练照跑、PSNR 照出，但那个数解释的
是另一个条件 —— 拿它做 decomposition 会得出错误结论且无法自查。

判据：bake 出来的位姿，其残余误差必须等于 pose_residual 用同一份增量算出的
残余误差（后者已独立自检通过 1e-15）。两条完全不同的代码路径算出同一个数，
才说明约定是对的。
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from pose_noise import rodrigues, perturb_one, bake_learned
from pose_residual import residual_one, rot_angle_deg


class FakeCam(object):
    """只带 bake_learned 用到的字段，避免依赖官方 CameraInfo 的全部字段"""

    def __init__(self, name, R, T):
        self.image_name = name
        self.R = R
        self.T = T

    def _replace(self, **kw):
        c = FakeCam(self.image_name, self.R, self.T)
        for k, v in kw.items():
            setattr(c, k, v)
        return c


def main():
    rng = np.random.default_rng(7)
    ok = True

    cams, learned, truth = [], {}, {}
    for i in range(120):
        w = rng.normal(0, 1, 3)
        R_w2c = rodrigues(w / np.linalg.norm(w) * rng.uniform(0.3, 2.5))
        Rc, Tc = R_w2c.T, rng.normal(0, 3, 3)
        Rn, Tn, _, _ = perturb_one(Rc, Tc, rng, np.radians(0.5), 0.03)
        name = 'im{:04d}'.format(i)
        cams.append(FakeCam(name, Rn, Tn))
        # 随机一个"学到的"增量，不必是精确逆 —— 要验的是约定一致，不是效果
        wl = rng.normal(0, np.radians(0.6), 3)
        tl = rng.normal(0, 0.02, 3)
        learned[name] = dict(w=wl.tolist(), t=tl.tolist())
        truth[name] = (Rc, Tc, Rn, Tn, wl, tl)

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'pose_learned.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(dict(per_cam=learned), f)
        baked, info = bake_learned(cams, p)

    # [1] bake 后的位姿与干净位姿的差 == pose_residual 算的残余
    worst_r = worst_t = 0.0
    for c in baked:
        Rc, Tc, Rn, Tn, wl, tl = truth[c.image_name]
        ref_r, ref_t, _, _ = residual_one(Rc, Tc, Rn, Tn, wl, tl)
        # 从 bake 出来的位姿直接算它与干净位姿的偏差
        got_r = rot_angle_deg(np.asarray(c.R).T @ np.asarray(Rc).T.T)
        cb = -(np.asarray(c.R) @ np.asarray(c.T))
        cc = -(np.asarray(Rc) @ np.asarray(Tc))
        got_t = float(np.linalg.norm(cb - cc))
        worst_r = max(worst_r, abs(got_r - ref_r))
        worst_t = max(worst_t, abs(got_t - ref_t))
    print('[1] bake 位姿的残余 vs pose_residual 算的残余：'
          '旋转最大差 {:.3e} 度，平移最大差 {:.3e}'.format(worst_r, worst_t))
    if worst_r > 1e-9 or worst_t > 1e-12:
        ok = False
        print('    不通过：bake 与 render_pose 的约定不一致')

    # [2] 零增量 bake 必须原封不动
    zero = {k: dict(w=[0, 0, 0], t=[0, 0, 0]) for k in learned}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'z.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(dict(per_cam=zero), f)
        b0, _ = bake_learned(cams, p)
    worst = max(max(float(np.abs(np.asarray(a.R) - np.asarray(b.R)).max()),
                    float(np.abs(np.asarray(a.T) - np.asarray(b.T)).max()))
                for a, b in zip(cams, b0))
    print('[2] 零增量 bake -> 位姿不变，最大差 {:.3e}'.format(worst))
    if worst > 1e-12:
        ok = False

    # [3] 相机数对上，且缺名字必须报错而不是静默跳过
    print('[3] baked={} / 输入={}'.format(info['baked'], len(cams)))
    if info['baked'] != len(cams):
        ok = False
    try:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'p.json')
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(dict(per_cam={k: learned[k]
                                        for k in list(learned)[:5]}), f)
            bake_learned(cams, p)
        print('    不通过：缺名字没报错')
        ok = False
    except SystemExit:
        print('    缺名字会报错，符合预期')

    print('\n全部通过' if ok else '\n有不通过项')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
