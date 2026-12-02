"""位姿噪声注入：不修改官方文件，给 COLMAP 位姿加已知量级的扰动。

坐标约定（这里写错，噪声量级就没有物理意义）：
  CameraInfo.R = transpose(qvec2rotmat(qvec)) = R_c2w
  CameraInfo.T = tvec                         = t_w2c
  getWorld2View2 里 Rt[:3,:3] = R.transpose() 才回到 R_w2c

  扰动定义在相机自身坐标系下：
    R_w2c' = dR @ R_w2c    =>  R_stored' = R_stored @ dR.T
    t_w2c' = t_w2c + d     （|d| 就是相机中心的位移量，因为 |R_w2c.T @ d| = |d|）

  于是 rot_deg 是"相机朝向偏了多少度"、trans 是"相机位置偏了多少世界单位"，
  两个数都能直接写进论文，不需要再解释成某个内部量。

噪声分布沿用 BARF 的做法：在 se(3) 上各分量独立高斯。
  轴角向量 w ~ N(0, sigma_rot^2 I3)，sigma_rot 由 --rot_deg 给（度）
  平移     d ~ N(0, sigma_t^2  I3)，sigma_t = trans_ratio * scene_radius
实际角度误差 |w| 服从 chi(3) 分布，均值约 1.6*sigma，所以一律**实测记录**，
论文里报实测均值/中位数，不报输入的 sigma。
"""
import os
import json
import numpy as np

# 只给训练位姿加噪、测试位姿保持 GT。理由：
# 若测试位姿也加噪，PSNR 下降里混了"渲的根本不是同一个视角"这一项，
# 与"重建出的场景被破坏"分不开。前提验证要的是后者。
SPLIT_TRAIN = 'train'
SPLIT_ALL = 'all'


def rodrigues(w):
    """轴角向量 -> 旋转矩阵。w 的模长是弧度。"""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return (np.eye(3) + np.sin(theta) * K
            + (1.0 - np.cos(theta)) * (K @ K))


def cam_center(R_stored, T):
    """R_stored=R_c2w, T=t_w2c -> 世界系下的相机中心 -R_w2c.T @ t = -R_stored @ t"""
    return -(R_stored @ T)


def perturb_one(R_stored, T, rng, sigma_rot_rad, sigma_t):
    """对单个相机加噪，返回 (R', T', 实测旋转误差(度), 实测平移误差)"""
    w = rng.normal(0.0, sigma_rot_rad, 3) if sigma_rot_rad > 0 else np.zeros(3)
    d = rng.normal(0.0, sigma_t, 3) if sigma_t > 0 else np.zeros(3)
    dR = rodrigues(w)
    R_new = R_stored @ dR.T
    T_new = T + d
    return (R_new, T_new,
            np.degrees(np.linalg.norm(w)), float(np.linalg.norm(d)))


def scene_radius(cams):
    """与 getNerfppNorm 一致的半径定义，用来把 trans_ratio 换成世界单位。
    直接复用官方函数，避免我这里算的半径和训练里用的不是一个数。"""
    from scene.dataset_readers import getNerfppNorm
    return float(getNerfppNorm(cams)['radius'])


def inject(cam_infos, rot_deg=0.0, trans_ratio=0.0, seed=0,
           split=SPLIT_TRAIN, radius=None):
    """对 CameraInfo 列表加噪，返回 (新列表, 统计 dict)。

    split=train 时只动 is_test=False 的相机；测试位姿保持 GT。
    """
    if radius is None:
        radius = scene_radius([c for c in cam_infos if not c.is_test])
    sigma_rot = np.radians(rot_deg)
    sigma_t = trans_ratio * radius
    rng = np.random.default_rng(seed)

    out, errs_r, errs_t, n_hit = [], [], [], 0
    per_cam = {}
    for c in cam_infos:
        if split == SPLIT_TRAIN and c.is_test:
            out.append(c)
            continue
        R_new, T_new, er, et = perturb_one(c.R, c.T, rng, sigma_rot, sigma_t)
        out.append(c._replace(R=R_new, T=T_new))
        errs_r.append(er)
        errs_t.append(et)
        n_hit += 1
        # 逐相机存**干净**位姿，用来离线算残余误差。
        # 键用 image_name 不用 uid：官方 camera_utils.py:66 的 uid 是
        # Scene 里 shuffle **之后**的枚举序号，与这里的 COLMAP 顺序不对应，
        # 用 uid 对齐会静默算出一个看着合理的错数。
        per_cam[c.image_name] = dict(
            R_clean=np.asarray(c.R).tolist(), T_clean=np.asarray(c.T).tolist(),
            R_noisy=np.asarray(R_new).tolist(), T_noisy=np.asarray(T_new).tolist(),
            rot_err_deg=float(er), trans_err=float(et))

    def stat(v):
        if not v:
            return dict(mean=0.0, median=0.0, p95=0.0, max=0.0)
        a = np.asarray(v)
        return dict(mean=float(a.mean()), median=float(np.median(a)),
                    p95=float(np.percentile(a, 95)), max=float(a.max()))

    info = dict(rot_deg_sigma=rot_deg, trans_ratio=trans_ratio, seed=seed,
                split=split, scene_radius=radius, sigma_t_world=sigma_t,
                n_perturbed=n_hit, n_total=len(cam_infos),
                rot_err_deg=stat(errs_r), trans_err_world=stat(errs_t))
    if errs_t:
        info['trans_err_ratio'] = stat([e / radius for e in errs_t])
    info['per_cam'] = per_cam
    return out, info


def bake_learned(cam_infos, learned_json):
    """把 train_pose_opt 学到的增量固化进位姿，返回 (新列表, 统计)。

    用途：E3 条件 —— 位姿固定在"带噪+已校正"的状态从头重训高斯，
    测出残余位姿误差的**纯代价**，不依赖退化曲线插值。

    几何与 render_pose 一致：R_w2c_eff = dR_l @ R_w2c_noisy，
    t_eff = dR_l @ t_noisy + dt_l。换成存储约定 R_stored = R_w2c.T：
        R_stored_eff = (dR_l @ R_stored_noisy.T).T = R_stored_noisy @ dR_l.T
    键用 image_name，不用 uid（uid 是 shuffle 后的序号，见 inject 里的注释）。
    """
    with open(learned_json, 'r', encoding='utf-8') as f:
        li = json.load(f)
    pc = li.get('per_cam')
    if not pc:
        raise SystemExit(learned_json + ' 里没有 per_cam')
    if any(k.startswith('uid_') for k in pc):
        raise SystemExit('learned 的键是 uid 而非 image_name，无法跨进程对齐')

    out, n_hit, miss = [], 0, []
    for c in cam_infos:
        rec = pc.get(c.image_name)
        if rec is None:
            miss.append(c.image_name)
            out.append(c)
            continue
        dR = rodrigues(np.asarray(rec['w'], dtype=float))
        dt = np.asarray(rec['t'], dtype=float)
        R_new = np.asarray(c.R, dtype=float) @ dR.T
        T_new = dR @ np.asarray(c.T, dtype=float) + dt
        out.append(c._replace(R=R_new, T=T_new))
        n_hit += 1
    if miss:
        raise SystemExit('有 {} 个训练相机在 learned 里找不到，例如 {}'.format(
            len(miss), miss[:3]))
    return out, dict(baked=n_hit, src=os.path.abspath(learned_json))


def patch_colmap_reader(rot_deg=0.0, trans_ratio=0.0, seed=0,
                        split=SPLIT_TRAIN, dump=None,
                        fix_norm=False, bake=None):
    """替换 sceneLoadTypeCallbacks['Colmap']，在 SceneInfo 返回前加噪。

    半径先用**干净**训练位姿算（保证不同噪声档位的 sigma_t 是同一个尺度，
    否则噪声越大半径越大、自变量不干净），加噪后 nerf_normalization 再用
    带噪位姿重算 —— 因为真实场景下你只有带噪位姿，归一化也只能基于它。
    """
    from scene import dataset_readers as dr

    orig = dr.sceneLoadTypeCallbacks['Colmap']

    def wrapped(*a, **kw):
        si = orig(*a, **kw)
        if rot_deg == 0.0 and trans_ratio == 0.0:
            print('[pose_noise] rot=0 trans=0，位姿未改动（base 组）')
            return si
        clean_norm = dr.getNerfppNorm(si.train_cameras)
        radius = float(clean_norm['radius'])
        tr, info = inject(si.train_cameras, rot_deg, trans_ratio, seed,
                          split, radius)
        if bake:
            tr, bi = bake_learned(tr, bake)
            info['bake'] = bi
            print('[pose_noise] 已固化学到的位姿增量到 {} 个相机（E3 条件）'
                  .format(bi['baked']))
        te = si.test_cameras
        if split == SPLIT_ALL:
            te, _ = inject(si.test_cameras, rot_deg, trans_ratio, seed + 10007,
                           SPLIT_ALL, radius)
        # fix_norm：把归一化锁到干净位姿算出的值。
        # 用途是拆混淆 —— 带噪位姿会改变 translate/radius，而它进而影响
        # lr 调度和致密化阈值。若这部分占比可观，那 7.57 dB 里就有一块不是
        # 几何损伤而是超参被错误缩放，那不是发现而是实现细节没控住。
        # 默认 False（真实场景下只有带噪位姿，归一化也只能基于它）。
        norm = clean_norm if fix_norm else dr.getNerfppNorm(tr)
        info['fix_norm'] = bool(fix_norm)
        info['radius_clean'] = radius
        info['radius_noisy'] = float(dr.getNerfppNorm(tr)['radius'])
        # 实测测试位姿是否真的没被动过。上面 inject 传的是 train_cameras，
        # 所以 info['n_total'] 恒等于训练相机数，那个比值证明不了隔离。
        # 这里逐元素比对测试位姿的前后，才是真的核对。
        n_te_moved = sum(
            1 for a, b in zip(si.test_cameras, te)
            if not (np.array_equal(a.R, b.R) and np.array_equal(a.T, b.T)))
        info['n_test'] = len(te)
        info['n_test_moved'] = n_te_moved
        info['n_train'] = len(tr)
        print('[pose_noise] sigma_rot={:.3f}deg sigma_t={:.5f} | '
              '实测旋转误差 mean={:.3f}deg p95={:.3f}deg | '
              '实测平移误差 mean={:.5f}({:.4f}R) | '
              '训练加噪 {}/{}，测试被动 {}/{}'.format(
                  rot_deg, info['sigma_t_world'],
                  info['rot_err_deg']['mean'], info['rot_err_deg']['p95'],
                  info['trans_err_world']['mean'],
                  info.get('trans_err_ratio', {}).get('mean', 0.0),
                  info['n_perturbed'], len(tr),
                  n_te_moved, len(te)))
        if dump:
            os.makedirs(os.path.dirname(os.path.abspath(dump)), exist_ok=True)
            with open(dump, 'w', encoding='utf-8') as f:
                json.dump(info, f, indent=2, ensure_ascii=False)
            print('[pose_noise] 噪声统计已写入 ' + dump)
        return si._replace(train_cameras=tr, test_cameras=te,
                           nerf_normalization=norm)

    dr.sceneLoadTypeCallbacks['Colmap'] = wrapped
    # Scene 模块里是 from scene.dataset_readers import sceneLoadTypeCallbacks，
    # 拿到的是同一个 dict 对象，改 dict 内容即可，不需要再补 scene.Scene。
    return orig
