"""算联合优化之后**还剩多少位姿误差**，用来区分残差 4 dB 的两种来源。

要回答的问题：增量量级学到了注入的 98%（0.772° vs 0.788°），dB 却只补回
47%。量级对上只是必要条件不是充分条件 —— 219 个相机各自朝随机方向被扰动，
学到"平均 0.77°"不等于"每个都朝正确方向 0.77°"。两种可能：
  (1) 残余位姿误差：方向大体对但不精确，每个相机校正后还剩一点。
      对照退化曲线，残余 0.16° 本身就值 -2.93 dB，只要残余在这个量级，
      4 dB 的大部分就被它解释掉了 -> 方法该攻位姿优化精度
  (2) 不可逆的几何损伤：热身期高斯已按错位姿收敛，后面位姿改对也回不来
      -> 攻位姿是白费力气，该攻高斯本身的抗噪
两者指向完全不同的方法，分清之前不设计方法。

几何（写错就会算出一个看着合理的错数）：
  注入   R_w2c_noisy = dR_n @ R_w2c_clean，  t_noisy = t_clean + d_n
  施加增量 R_eff = dR_l @ R_w2c_noisy，      t_eff = dR_l @ t_noisy + dt_l
  残余旋转 = R_eff @ R_w2c_clean^T = dR_l @ dR_n 的转角，学对了是单位阵
  残余平移 = 相机中心距离，与注入时报的 |d| 同一定义，可直接跟曲线比

对齐用 image_name。**不能用 uid**：官方 camera_utils.py:66 的 uid 是 Scene
里 shuffle 之后的枚举序号，与注入时的 COLMAP 顺序不对应。
"""
import json
import numpy as np

from pose_noise import rodrigues, cam_center


def stat(v):
    if len(v) == 0:
        return dict(mean=0.0, median=0.0, p95=0.0, max=0.0)
    a = np.asarray(v, dtype=float)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max=float(a.max()))


def rot_angle_deg(R):
    """旋转矩阵的转角（度）。

    用 atan2(sin, cos) 而不是 arccos((tr-1)/2)：后者在单位阵附近导数无穷，
    delta_c~1e-16 会放大成 ~1.6e-6 度的误差。本脚本恰好要在"残余接近零"的
    区间做判断，那个地板会掩盖真实的小残余。sin 由反对称部分给出，θ→0 时
    它本身就是 O(θ)，相对精度不退化。
    """
    R = np.asarray(R, dtype=float)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                  R[1, 0] - R[0, 1]], dtype=float)
    s = 0.5 * float(np.linalg.norm(v))
    c = (float(np.trace(R)) - 1.0) / 2.0
    return float(np.degrees(np.arctan2(s, c)))


def residual_one(R_clean_stored, T_clean, R_noisy_stored, T_noisy, w_l, t_l):
    """单相机残余误差。

    入参的 R_*_stored 都是 R_c2w（CameraInfo.R 的约定），内部转成 R_w2c 算。
    返回 (残余旋转度, 残余平移, 施加增量前的旋转度, 施加前的平移)。
    """
    Rc = np.asarray(R_clean_stored, dtype=float)
    Rn = np.asarray(R_noisy_stored, dtype=float)
    Tc = np.asarray(T_clean, dtype=float)
    Tn = np.asarray(T_noisy, dtype=float)

    Rc_w2c = Rc.T
    Rn_w2c = Rn.T

    dR_l = rodrigues(np.asarray(w_l, dtype=float))
    dt_l = np.asarray(t_l, dtype=float)

    # 施加学到的增量后的有效位姿
    R_eff = dR_l @ Rn_w2c
    T_eff = dR_l @ Tn + dt_l

    res_rot = rot_angle_deg(R_eff @ Rc_w2c.T)
    # 相机中心：R_stored = R_w2c.T，cam_center 要的是 R_stored
    c_eff = cam_center(R_eff.T, T_eff)
    c_clean = cam_center(Rc, Tc)
    res_trans = float(np.linalg.norm(c_eff - c_clean))

    # 施加前（= 注入的原始误差），用来核对本脚本算的和注入时报的一致
    pre_rot = rot_angle_deg(Rn_w2c @ Rc_w2c.T)
    pre_trans = float(np.linalg.norm(cam_center(Rn, Tn) - c_clean))
    return res_rot, res_trans, pre_rot, pre_trans


def collect(noise_json, learned_json):
    """返回 (汇总 dict, 逐相机 list)。名字对不上会直接报错而不是静默跳过。"""
    with open(noise_json, 'r', encoding='utf-8') as f:
        ni = json.load(f)
    with open(learned_json, 'r', encoding='utf-8') as f:
        li = json.load(f)

    npc = ni.get('per_cam')
    lpc = li.get('per_cam')
    if not npc:
        raise SystemExit('{} 里没有 per_cam，需用加了逐相机落盘的 '
                         'pose_noise.py 重跑'.format(noise_json))
    if not lpc:
        raise SystemExit('{} 里没有 per_cam，需用加了逐相机落盘的 '
                         'train_pose_opt.py 重跑'.format(learned_json))
    if any(k.startswith('uid_') for k in lpc):
        raise SystemExit('learned 的键是 uid 而非 image_name，无法跨进程对齐')

    miss = set(lpc) - set(npc)
    if miss:
        raise SystemExit('有 {} 个相机在噪声记录里找不到，例如 {}'.format(
            len(miss), sorted(miss)[:3]))

    rows, res_r, res_t, pre_r, pre_t, chk = [], [], [], [], [], []
    radius = float(ni['scene_radius'])
    for name in sorted(lpc):
        n, l = npc[name], lpc[name]
        rr, rt, pr, pt = residual_one(
            n['R_clean'], n['T_clean'], n['R_noisy'], n['T_noisy'],
            l['w'], l['t'])
        rows.append(dict(name=name, res_rot_deg=rr, res_trans=rt,
                         pre_rot_deg=pr, pre_trans=pt))
        res_r.append(rr); res_t.append(rt); pre_r.append(pr); pre_t.append(pt)
        # 自核对：本脚本算出的"施加前误差"必须等于注入时记录的实测值
        chk.append(abs(pr - float(n['rot_err_deg'])))

    summary = dict(
        n_cam=len(rows), scene_radius=radius,
        res_rot_deg=stat(res_r), res_trans=stat(res_t),
        res_trans_ratio=stat([v / radius for v in res_t]),
        pre_rot_deg=stat(pre_r), pre_trans=stat(pre_t),
        selfcheck_pre_rot_max_err=float(max(chk)) if chk else 0.0,
        learned_mag={k: li[k] for k in li if k != 'per_cam'})
    return summary, rows


# 退化曲线上的锚点（实测旋转均值 -> PSNR），用来把残余误差换算成"还欠多少 dB"
CURVE = [(0.0, 25.447), (0.157689, 22.521), (0.788446, 17.881),
         (1.576891, 16.048)]


def psnr_at(rot_deg):
    """按退化曲线线性插值，估计某个残余旋转量级对应的 PSNR。
    只是数量级判断，不当精确结论用。"""
    if rot_deg <= CURVE[0][0]:
        return CURVE[0][1]
    for (x0, y0), (x1, y1) in zip(CURVE, CURVE[1:]):
        if rot_deg <= x1:
            k = (rot_deg - x0) / (x1 - x0)
            return y0 + k * (y1 - y0)
    return CURVE[-1][1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--noise', required=True, help='pose_noise.json')
    ap.add_argument('--learned', required=True, help='pose_learned.json')
    ap.add_argument('--out', default=None, help='汇总写到哪个 json')
    ap.add_argument('--psnr_on', type=float, default=None,
                    help='实验组实测 PSNR，给了就一并做归因')
    a = ap.parse_args()

    s, rows = collect(a.noise, a.learned)
    print('相机 {} 个，场景半径 {:.4f}'.format(s['n_cam'], s['scene_radius']))
    print('自核对：本脚本重算的注入前旋转误差 vs 注入时记录，最大差 '
          '{:.2e} 度{}'.format(s['selfcheck_pre_rot_max_err'],
                              '' if s['selfcheck_pre_rot_max_err'] < 1e-6
                              else '  <- 偏大，对齐可能有问题'))
    print()
    print('             旋转(度)                    平移(世界/半径比)')
    for tag, kr, kt in (('优化前', 'pre_rot_deg', 'pre_trans'),
                        ('优化后残余', 'res_rot_deg', 'res_trans')):
        r, t = s[kr], s[kt]
        print('{:<10} mean {:.4f} p95 {:.4f} max {:.4f} | '
              'mean {:.5f} ({:.5f}R)'.format(
                  tag, r['mean'], r['p95'], r['max'],
                  t['mean'], t['mean'] / s['scene_radius']))

    rr = s['res_rot_deg']['mean']
    keep = rr / s['pre_rot_deg']['mean'] if s['pre_rot_deg']['mean'] else 0.0
    print()
    print('残余/注入 = {:.1%}（越小说明位姿校正得越准）'.format(keep))
    est = psnr_at(rr)
    print('按退化曲线插值，残余 {:.4f} 度单独对应 PSNR 约 {:.2f}'.format(rr, est))
    if a.psnr_on is not None:
        print('实测实验组 PSNR {:.3f}，曲线估计 {:.2f}，差 {:+.2f} dB'.format(
            a.psnr_on, est, a.psnr_on - est))
        print('  差值≈0  -> 残差几乎全由残余位姿误差解释（方向1，攻位姿精度）')
        print('  实测明显更低 -> 还有位姿之外的不可逆损伤（方向2，攻高斯抗噪）')

    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(dict(summary=s, per_cam=rows), f, indent=2,
                      ensure_ascii=False)
        print('已写入 ' + a.out)


if __name__ == '__main__':
    main()
