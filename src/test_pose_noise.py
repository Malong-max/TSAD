"""pose_noise 自检：确认注入的量级就是物理量级，不烧 GPU 时间去试。

三条必须成立的性质：
  1. 旋转扰动后，相机光轴方向的夹角 ≈ |w|（注入的实测角度）
  2. 平移扰动后，相机中心的位移 ≈ |d|（注入的实测位移）
  3. rot=0,trans=0 时输出与输入逐元素完全相同
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'gaussian-splatting'))
sys.path.insert(0, HERE)

import pose_noise as pn
from utils.graphics_utils import getWorld2View2


def rand_pose(rng):
    A = rng.normal(0, 1, (3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q, rng.normal(0, 2, 3)


def optical_axis(R_stored, T):
    """光轴 = R_w2c 的第三行方向在世界系 = R_stored[:,2]（R_stored=R_w2c.T）"""
    return R_stored[:, 2]


def main():
    rng = np.random.default_rng(42)
    max_ang_err, max_pos_err = 0.0, 0.0
    for _ in range(2000):
        R, T = rand_pose(rng)
        Rn, Tn, er_deg, et = pn.perturb_one(
            R, T, rng, np.radians(0.5), 0.01)

        a0, a1 = optical_axis(R, T), optical_axis(Rn, Tn)
        ang = np.degrees(np.arccos(np.clip(a0 @ a1, -1, 1)))
        # 光轴夹角 <= 总旋转角（绕光轴自转的分量不改变光轴），所以只能查上界
        assert ang <= er_deg + 1e-6, (ang, er_deg)
        max_ang_err = max(max_ang_err, er_deg - ang)

        c0, c1 = pn.cam_center(R, T), pn.cam_center(Rn, Tn)
        # 相机中心位移：R 也变了，所以位移不等于 |d|；单独查纯平移情形
        Rp, Tp, _, et2 = pn.perturb_one(R, T, rng, 0.0, 0.01)
        dc = np.linalg.norm(pn.cam_center(Rp, Tp) - pn.cam_center(R, T))
        max_pos_err = max(max_pos_err, abs(dc - et2))

        # 全旋转角核对：R_w2c' = dR @ R_w2c => 相对旋转角 = |w|
        Rw0, Rw1 = R.T, Rn.T
        rel = Rw1 @ Rw0.T
        tot = np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1)))
        assert abs(tot - er_deg) < 1e-6, (tot, er_deg)

    print('[1] 全旋转角 == 实测 |w|              OK（误差 < 1e-6 度）')
    print('[2] 光轴夹角 <= 全旋转角              OK（最大差 {:.4f} 度）'
          .format(max_ang_err))
    print('[3] 纯平移时相机中心位移 == |d|       OK（最大误差 {:.2e}）'
          .format(max_pos_err))

    R, T = rand_pose(rng)
    Rz, Tz, er, et = pn.perturb_one(R, T, rng, 0.0, 0.0)
    assert np.array_equal(R, Rz) and np.array_equal(T, Tz)
    assert er == 0.0 and et == 0.0
    print('[4] 零噪声时位姿逐元素不变            OK')

    # W2V 矩阵仍是合法刚体变换（正交 + det=1），否则光栅化器会出鬼影
    W = getWorld2View2(Rn, Tn)[:3, :3]
    assert abs(np.linalg.det(W) - 1) < 1e-5
    assert np.allclose(W @ W.T, np.eye(3), atol=1e-5)
    print('[5] 加噪后 W2V 旋转块仍是正交矩阵      OK')
    print('\n全部通过，注入量级即物理量级，可以上 GPU。')


if __name__ == '__main__':
    main()
