"""pose_residual 的几何自检。合成数据，CPU，不需要训练结果。

要挡住的错：残余误差算式里 dR 的乘法顺序、转置、相机中心定义只要有一处
写反，都会算出一个看着合理的数（量级差不多、非负、有分布），肉眼查不出来。
所以用"构造已知答案"的方式验。
"""
import numpy as np

from pose_noise import rodrigues, perturb_one, cam_center
from pose_residual import residual_one, rot_angle_deg


def rand_pose(rng):
    """随机生成一个合法的 (R_stored=R_c2w, T=t_w2c)"""
    w = rng.normal(0, 1, 3)
    R_w2c = rodrigues(w / np.linalg.norm(w) * rng.uniform(0.3, 2.5))
    T = rng.normal(0, 3, 3)
    return R_w2c.T, T


def main():
    rng = np.random.default_rng(1234)
    ok = True

    # [1] 学到的增量恰好是注入的逆 -> 残余必须为 0
    worst_r = worst_t = 0.0
    for _ in range(200):
        Rc, Tc = rand_pose(rng)
        sig_r, sig_t = np.radians(0.5), 0.03
        Rn, Tn, _, _ = perturb_one(Rc, Tc, rng, sig_r, sig_t)
        # 注入: R_w2c_n = dR_n @ R_w2c_c, t_n = t_c + d
        # 精确逆: dR_l = dR_n^T, 且 dR_l @ t_n + dt_l = t_c
        dR_n = Rn.T @ Rc          # = R_w2c_n @ R_w2c_c^T
        dR_l = dR_n.T
        dt_l = Tc - dR_l @ Tn
        # dR_l 转回轴角喂给 residual_one
        ang = rot_angle_deg(dR_l)
        if ang < 1e-9:
            w_l = np.zeros(3)
        else:
            th = np.radians(ang)
            ax = np.array([dR_l[2, 1] - dR_l[1, 2],
                           dR_l[0, 2] - dR_l[2, 0],
                           dR_l[1, 0] - dR_l[0, 1]]) / (2 * np.sin(th))
            w_l = ax * th
        rr, rt, pr, pt = residual_one(Rc, Tc, Rn, Tn, w_l, dt_l)
        worst_r = max(worst_r, rr)
        worst_t = max(worst_t, rt)
    print('[1] 精确逆增量 -> 残余旋转 {:.3e} 度，残余平移 {:.3e}'.format(
        worst_r, worst_t))
    if worst_r > 1e-6 or worst_t > 1e-9:
        ok = False
        print('    不通过：算式里有转置/顺序错误')

    # [2] 零增量 -> 残余必须等于注入的实测误差
    worst = 0.0
    for _ in range(200):
        Rc, Tc = rand_pose(rng)
        Rn, Tn, er, et = perturb_one(Rc, Tc, rng, np.radians(0.5), 0.03)
        rr, rt, pr, pt = residual_one(Rc, Tc, Rn, Tn, np.zeros(3), np.zeros(3))
        # 零增量时残余 == 施加前 == 注入记录
        worst = max(worst, abs(rr - er), abs(pr - er), abs(rt - pt))
    print('[2] 零增量 -> 残余 == 注入实测，最大差 {:.3e}'.format(worst))
    if worst > 1e-8:
        ok = False
        print('    不通过：残余定义与注入记录不是同一个量')

    # [3] 纯平移注入时，残余平移必须等于 |d|（与 pose_noise 的定义一致）
    worst = 0.0
    for _ in range(200):
        Rc, Tc = rand_pose(rng)
        Rn, Tn, er, et = perturb_one(Rc, Tc, rng, 0.0, 0.05)
        rr, rt, _, _ = residual_one(Rc, Tc, Rn, Tn, np.zeros(3), np.zeros(3))
        worst = max(worst, abs(rt - et), rr)
    print('[3] 纯平移 -> 残余平移==|d| 且残余旋转==0，最大差 {:.3e}'.format(worst))
    if worst > 1e-8:
        ok = False

    # [4] 半量校正：残余应明显小于注入但不为零（挡住"符号搞反反而变大"）
    pre_l, res_l = [], []
    for _ in range(200):
        Rc, Tc = rand_pose(rng)
        Rn, Tn, er, et = perturb_one(Rc, Tc, rng, np.radians(0.5), 0.03)
        dR_n = Rn.T @ Rc
        ang = rot_angle_deg(dR_n)
        th = np.radians(ang)
        ax = np.array([dR_n[2, 1] - dR_n[1, 2], dR_n[0, 2] - dR_n[2, 0],
                       dR_n[1, 0] - dR_n[0, 1]]) / (2 * np.sin(th))
        w_l = -ax * th * 0.5      # 反向一半
        dt_l = (Tc - Tn) * 0.5
        rr, rt, pr, pt = residual_one(Rc, Tc, Rn, Tn, w_l, dt_l)
        pre_l.append(pr); res_l.append(rr)
    ratio = np.mean(res_l) / np.mean(pre_l)
    print('[4] 反向半量校正 -> 残余/注入 = {:.3f}（应接近 0.5）'.format(ratio))
    if not 0.4 < ratio < 0.6:
        ok = False
        print('    不通过：校正方向或量级的符号有问题')

    print('\n全部通过' if ok else '\n有不通过项')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
