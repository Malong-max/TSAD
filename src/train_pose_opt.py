"""带位姿联合优化的训练入口。这是"联合优化能补回多少 dB"的基线实现。

用法（在 0.5° 噪声上开联合优化）：
  python src/train_pose_opt.py -s data/tandt/truck -m output/po_r0.5 \
      --eval -r 1 --iterations 30000 --rot_deg 0.5 --trans_ratio 0.005 \
      --opt_pose

对照组（同样噪声、不开联合优化，但走同一渲染路径）：
  ...同上，去掉 --opt_pose

重要：对照组也必须经过本脚本（--force_precomp 默认开），
否则两组会多一个"渲染路径不同"的差异项。已有的 pose_s0_r* 结果
是用官方路径跑的，只能当参考，不能直接当这组实验的对照。

## 不修改官方 train.py 的做法

train.py 里 render 是模块级导入的名字（from gaussian_renderer import render），
所以替换 gaussian_renderer.render 不够 —— train.py 的全局命名空间里已经
绑定了原函数。这里用 runpy 前先改 gaussian_renderer.render，
再让 train.py 自己去 import，拿到的就是替换后的。
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)


def parse_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--rot_deg', type=float, default=0.0)
    ap.add_argument('--trans_ratio', type=float, default=0.0)
    ap.add_argument('--noise_seed', type=int, default=0)
    ap.add_argument('--opt_pose', action='store_true',
                    help='开启位姿联合优化')
    # 学习率量级是按"需要走多远"定的，不是随手取的：
    # 待修正的旋转约 0.8°=0.014 rad，平移约 0.008R=0.047 世界单位。
    # Adam 的步长约等于 lr（梯度被归一化），所以 1e-4 需要约 140 步走到位，
    # 在 30000 步的预算里很宽裕。1e-3 则 14 步就走过头，必然震荡 ——
    # smoke 测试用 1e-3 时联合优化反而比对照差 2.7 dB，就是这个原因。
    ap.add_argument('--pose_lr_rot', type=float, default=1e-4,
                    help='旋转增量学习率（弧度/步）')
    ap.add_argument('--pose_lr_trans', type=float, default=3e-4,
                    help='平移增量学习率（世界单位/步）')
    ap.add_argument('--pose_lr_final_mult', type=float, default=0.01,
                    help='末期学习率倍数，余弦衰减。位姿后期要减速，'
                         '否则在最优点附近震荡')
    ap.add_argument('--pose_start', type=int, default=1000,
                    help='前若干步只训高斯。点云没成形时位姿梯度基本是噪声，'
                         '此时改位姿等于用错梯度做错更新')
    ap.add_argument('--no_exact_sh', action='store_true',
                    help='关闭精确 SH（消融用）')
    ap.add_argument('--fix_norm', action='store_true',
                    help='归一化锁到干净位姿的值，用来拆归一化混淆')
    # --- 频率选择性加权（方法，见 src/pose_wf.py）---
    ap.add_argument('--wf', action='store_true',
                    help='启用按位姿可信度的高频损失衰减')
    ap.add_argument('--wf_sigma', type=float, default=2.0,
                    help='低通高斯 sigma（像素）。2.0 对应约 4 像素以下算高频，'
                         '与 0.1164 度残余在 979x546 上造成的位移量级相当')
    ap.add_argument('--wf_lam', type=float, default=3.0,
                    help='衰减强度。抖动为中位数 2 倍的相机权重降到 exp(-3)=0.05')
    ap.add_argument('--wf_beta', type=float, default=0.99,
                    help='抖动量 EMA 系数')
    ap.add_argument('--wf_start', type=int, default=7000,
                    help='生效步数。必须晚于 pose_start 且留足抖动统计时间：'
                         '太早时所有相机都在大幅移动，抖动量无区分度')
    # --- 位姿误差感知的联合方法（src/pose_aware.py），三个机制独立开关 ---
    ap.add_argument('--pa_floor', action='store_true',
                    help='机制A：位姿误差感知的尺度下限')
    ap.add_argument('--pa_tau', type=float, default=0.05,
                    help='下限安全系数。勿设 1.0，见 pose_aware.TAU_DEFAULT 的'
                         '校准说明（下限会超过典型高斯尺度 3.5~8.5 倍）')
    ap.add_argument('--pa_freq', action='store_true',
                    help='机制B：渐进频率，早期只用低频监督')
    ap.add_argument('--pa_freq_full', type=int, default=20000,
                    help='高频完全放开的迭代数')
    ap.add_argument('--pa_jitter', action='store_true',
                    help='机制C：位姿抖动采样（开销最大）')
    ap.add_argument('--pa_eps_rot', type=float, default=0.1164,
                    help='残余旋转误差(度)，默认取 STEP3 实测值')
    ap.add_argument('--pa_eps_t_ratio', type=float, default=0.00185,
                    help='残余平移误差(相对 scene_radius)，默认取 STEP3 实测值')
    ap.add_argument('--pa_start', type=int, default=7000,
                    help='三个机制共同的生效起点，须晚于 pose_start')
    # --- 细结构自适应致密化（src/adaptive_density.py）---
    ap.add_argument('--ad_gamma', type=float, default=0.0,
                    help='逐高斯阈值指数。0=官方行为（消融基准），建议 0.5')
    ap.add_argument('--ad_clamp_lo', type=float, default=0.2,
                    help='阈值倍率下限，防止最细高斯无限分裂爆显存')
    ap.add_argument('--ad_clamp_hi', type=float, default=5.0,
                    help='阈值倍率上限，防止粗高斯永不分裂')
    ap.add_argument('--ad_start', type=int, default=0,
                    help='生效起点。默认 0 = 从第一次致密化就生效')
    ap.add_argument('--ad_ref_q', type=float, default=0.25,
                    help='参考分位。0.25 = 只有最细的 25%% 高斯阈值降低。'
                         '勿用 0.5：中位数会让一半高斯阈值升高，抑制正常分裂')
    ap.add_argument('--ad_two_sided', action='store_true',
                    help='允许粗高斯阈值升高（消融用）。默认只降不升，'
                         '保证最坏情况退化为官方行为')
    known, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


# 位姿参数与优化器是跨 Scene/render 共享的，放模块级由 patch 填充
STATE = dict(delta=None, opt=None, cfg=None, iteration=0,
             cur_idx=None, n_cams=0, trust=None, wf_log=None,
             radius=None, jit_wrap=None, pa_log=None, ad_log=None)


def patch_all(cfg):
    """三处替换：Scene 构造后建位姿参数、render 换成带增量版、
    优化器 step 时带上位姿。都不动官方文件。"""
    import torch
    import gaussian_renderer
    from scene import Scene
    import pose_opt as po
    import render_pose as rp

    STATE['cfg'] = cfg

    # --- 1. Scene 构造完成后，按训练相机 uid 建位姿增量参数 ---
    orig_scene_init = Scene.__init__

    def scene_init(self, args, gaussians, *a, **kw):
        orig_scene_init(self, args, gaussians, *a, **kw)
        cams = self.getTrainCameras()
        uids = [c.uid for c in cams]
        names = [c.image_name for c in cams]
        delta = po.CameraPoseDelta(uids, names).cuda()
        STATE['delta'] = delta
        STATE['n_cams'] = len(uids)
        if cfg.opt_pose:
            STATE['opt'] = torch.optim.Adam([
                dict(params=[delta.w], lr=cfg.pose_lr_rot,
                     base_lr=cfg.pose_lr_rot, name='pose_rot'),
                dict(params=[delta.t], lr=cfg.pose_lr_trans,
                     base_lr=cfg.pose_lr_trans, name='pose_trans'),
            ], eps=1e-15)
            print('[train_pose_opt] 位姿联合优化已启用，{} 个相机，'
                  'lr_rot={} lr_trans={} 从第 {} 步开始'.format(
                      len(uids), cfg.pose_lr_rot, cfg.pose_lr_trans,
                      cfg.pose_start))
        else:
            print('[train_pose_opt] 位姿联合优化**未**启用（对照组），'
                  '但渲染路径与实验组相同')
        # 频率加权要知道相机数才能建 PoseTrust，所以放在这里而不是 patch_all
        # 开头。train.py 里 Scene 构造在 training_setup 之前，来得及。
        # scene_radius 用于把 pa_eps_t_ratio 换成世界单位。从落盘的
        # pose_noise.json 读：radius 在 patch_colmap_reader 的闭包里算完就
        # 丢了，而 json 里的 scene_radius 是同一个值（同一次 inject 写的）。
        if cfg.pa_floor or cfg.pa_jitter:
            import json as _j
            nf = STATE.get('noise_json')
            with open(nf, 'r', encoding='utf-8') as f:
                STATE['radius'] = float(_j.load(f)['scene_radius'])
            import math as _m
            import pose_aware as pa
            er = _m.radians(cfg.pa_eps_rot)
            et = cfg.pa_eps_t_ratio * STATE['radius']
            STATE['jit_wrap'] = pa.JitterWrap(delta, er, et)
            print('[pose_aware] radius={:.4f} eps_rot={:.3e}rad eps_t={:.5f} '
                  '| 下限={} tau={} 抖动={} 渐进频率={}'.format(
                      STATE['radius'], er, et, cfg.pa_floor, cfg.pa_tau,
                      cfg.pa_jitter, cfg.pa_freq))
        if cfg.wf:
            if not cfg.opt_pose:
                raise SystemExit('[pose_wf] --wf 需要 --opt_pose：'
                                 '可信度由位姿增量的抖动估计，不优化位姿时'
                                 '增量恒为零，权重无区分度')
            import pose_wf
            pose_wf.patch_loss(cfg, STATE)
        if cfg.pa_freq:
            if cfg.wf:
                raise SystemExit('[pose_aware] --pa_freq 与 --wf 都会替换 '
                                 'l1_loss，不能同时开（且 --wf 已实测无效）')
            import pose_aware as pa2
            pa2.patch_freq_loss(cfg, STATE)

    Scene.__init__ = scene_init

    # --- 2. render 换成带增量的版本 ---
    def render_shim(viewpoint_camera, pc, pipe, bg_color,
                    scaling_modifier=1.0, separate_sh=False,
                    override_color=None, use_trained_exp=False):
        # 只在启用联合优化且已过热身步数时才施加增量；
        # 对照组 delta 恒为零，但仍走 force_precomp 保证路径一致
        active = (cfg.opt_pose and STATE['iteration'] >= cfg.pose_start)
        # 记下当前相机在 delta 里的行号，供 l1_loss 的频率加权取权重。
        # 测试集评估走的是 render(..., 不同的调用点) 但同样经过这里，
        # 所以用 is_test 判断：测试相机不在 delta 里，索引无意义。
        d = STATE['delta']
        idx = None
        if d is not None and cfg.wf:
            idx = d.uid2idx.get(viewpoint_camera.uid)
        STATE['cur_idx'] = idx
        it = STATE['iteration']
        pa_on = it >= cfg.pa_start and STATE['radius'] is not None
        # 机制 A：尺度下限。eps 用实测残余，radius 从噪声统计读。
        floor = None
        if cfg.pa_floor and pa_on:
            import math as _m
            floor = (_m.radians(cfg.pa_eps_rot),
                     cfg.pa_eps_t_ratio * STATE['radius'], cfg.pa_tau)
        # 机制 C：位姿抖动采样。只在前向替换 delta，不进优化器状态。
        d_use = STATE['delta'] if active else None
        if cfg.pa_jitter and pa_on and d_use is not None:
            d_use = STATE['jit_wrap']
        return rp.render_with_delta(
            viewpoint_camera, pc, pipe, bg_color, d_use,
            scaling_modifier=scaling_modifier,
            exact_sh=not cfg.no_exact_sh,
            use_trained_exp=use_trained_exp,
            force_precomp=True, floor=floor)

    gaussian_renderer.render = render_shim

    # --- 3. 让位姿优化器跟着高斯优化器一起 step ---
    # train.py 里调的是 gaussians.optimizer.step()，所以在 GaussianModel
    # 建完优化器后把它的 step/zero_grad 包一层。这样迭代计数、热身、
    # step 时机都与官方完全同步，不需要猜 train.py 的内部结构。
    from scene.gaussian_model import GaussianModel
    orig_setup = GaussianModel.training_setup

    def setup(self, training_args):
        orig_setup(self, training_args)
        opt_obj = self.optimizer
        orig_step = opt_obj.step
        orig_zero = opt_obj.zero_grad

        total = training_args.iterations

        def step(*a, **kw):
            STATE['iteration'] += 1
            r = orig_step(*a, **kw)
            po_opt = STATE['opt']
            it = STATE['iteration']
            if po_opt is not None and it >= cfg.pose_start:
                # 余弦衰减：从 lr 降到 lr*final_mult
                import math as _m
                prog = min(1.0, max(0.0, (it - cfg.pose_start)
                                    / max(1, total - cfg.pose_start)))
                mult = (cfg.pose_lr_final_mult + (1 - cfg.pose_lr_final_mult)
                        * 0.5 * (1 + _m.cos(_m.pi * prog)))
                for g in po_opt.param_groups:
                    g['lr'] = g['base_lr'] * mult
                po_opt.step()
                # step 之后立刻记抖动：此时 w 是刚更新的值，与上一次的差就是
                # 本步实际位移。放在 step 之前会漏掉最后一步。
                if STATE['trust'] is not None:
                    STATE['trust'].update(STATE['delta'].w)
            return r

        def zero_grad(*a, **kw):
            if STATE['opt'] is not None:
                STATE['opt'].zero_grad(set_to_none=True)
            return orig_zero(*a, **kw)

        opt_obj.step = step
        opt_obj.zero_grad = zero_grad

    GaussianModel.training_setup = setup

    # --- 4. 细结构自适应致密化（与位姿优化正交，可独立开关）---
    if cfg.ad_gamma != 0.0:
        import adaptive_density as ad
        ad.patch(cfg, STATE)


def main():
    cfg = parse_args()
    dump = None
    for i, a in enumerate(sys.argv):
        if a in ('-m', '--model_path') and i + 1 < len(sys.argv):
            dump = os.path.abspath(
                os.path.join(sys.argv[i + 1], 'pose_noise.json'))
            outdir = os.path.abspath(sys.argv[i + 1])
    os.chdir(REPO)
    STATE['noise_json'] = dump

    import pose_noise
    pose_noise.patch_colmap_reader(cfg.rot_deg, cfg.trans_ratio,
                                   cfg.noise_seed, pose_noise.SPLIT_TRAIN,
                                   dump, fix_norm=cfg.fix_norm)
    patch_all(cfg)
    print('[train_pose_opt] 噪声 rot={}deg trans={}R | 联合优化={}{}'.format(
        cfg.rot_deg, cfg.trans_ratio, cfg.opt_pose,
        ' | 固定归一化' if cfg.fix_norm else ''))

    import runpy
    runpy.run_path(os.path.join(REPO, 'train.py'), run_name='__main__')

    # 训练完把学到的增量量级落盘，用来核对"位姿真的动了"
    if STATE['delta'] is not None and cfg.opt_pose:
        import json
        mag = STATE['delta'].magnitude()
        print('[train_pose_opt] 学到的位姿增量：'
              'rot 均值 {rot_deg_mean:.4f}度 最大 {rot_deg_max:.4f}度 | '
              'trans 均值 {trans_mean:.5f} 最大 {trans_max:.5f}'.format(**mag))
        if STATE['ad_log']:
            mag['ad_log'] = STATE['ad_log']
            a = STATE['ad_log']
            print('[adaptive_density] 首次 {} -> 末次 {} 个高斯，'
                  '末次阈值中位 {:.6f} (官方 0.000200)'.format(
                      a[0]['n_before'], a[-1]['n_after'], a[-1]['thr_median']))
        if STATE['trust'] is not None:
            mag['wf_final'] = STATE['trust'].stats()
            mag['wf_log'] = STATE['wf_log']
            print('[pose_wf] 最终权重：{}'.format(mag['wf_final']))
        mag['per_cam'] = STATE['delta'].dump_per_cam()
        with open(os.path.join(outdir, 'pose_learned.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(mag, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
