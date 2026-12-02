"""诊断：固定"干净"高斯，只优化带噪位姿，判定 0.11 度地板的成因。

## 判据（跑前写死，不许看到数再改）

残余旋转 mean：
  < 0.05 度   -> 地板来自"高斯吸收了位姿误差"。方案成立：在位姿优化期
                 压低高斯形变自由度，迫使光度残差由位姿解释。
  > 0.09 度   -> 地板是光度损失本身的信息极限，与高斯无关。方案否掉，
                 不写方法代码。
  0.05-0.09   -> 两者各占一半，需要再拆，同样先不写方法。

对照基准是联合优化的残余 0.1164 度（results/pose_residual_truck.json）。

## 为什么这个实验能分开两者

联合优化里高斯和位姿同时训练，高斯会朝"补偿当前位姿误差"的方向变形，
于是光度残差被高斯吃掉、位姿梯度消失，停在自洽平衡点 —— 这是猜测。
本实验的高斯来自 base（干净位姿、30000 iter），**不含任何位姿误差补偿**，
且全程冻结，不可能再去吸收。此时位姿优化面对的是一个"诚实"的场景，
它能走到多准，就是光度信息本身的上限。

## 为什么不用多视几何一致性（已否掉的方案）

COLMAP 的位姿就是用 images.bin 里的 2D 匹配做 BA 解出来的。本实验的噪声
是人工加在 BA 输出上、而匹配未加噪，所以重投影约束的最优解正是原始 COLMAP
位姿，能把人工噪声近乎完全消掉 —— 在本 benchmark 上出漂亮数字，但真实场景
里 COLMAP 误差本就是 BA 收敛后的残余，再跑 BA 没有增益。数字不迁移。

## 用法（12GB 机器，需要 base 的 30000 存盘点）

  python src/probe_frozen.py -s data/tandt/truck -m output/pose_s0_r0 \
      --eval -r 1 --quiet --steps 3000 --out results/probe_frozen.json

-m 指向 base 目录只为读它的 point_cloud，脚本不写 point_cloud；
噪声统计写成 probe_noise.json，不覆盖该目录已有的文件。
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

# 冻结的高斯参数名。列全是为了出错时报 AttributeError 而不是静默漏掉一个
# —— 漏掉任何一个，高斯就还能继续吸收误差，整个诊断失去意义。
GAUSSIAN_PARAMS = ('_xyz', '_features_dc', '_features_rest',
                   '_scaling', '_rotation', '_opacity')


def parse():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--rot_deg', type=float, default=0.5)
    ap.add_argument('--trans_ratio', type=float, default=0.005)
    ap.add_argument('--noise_seed', type=int, default=0,
                    help='必须与 po_on_r0.5b 一致，否则残余不可比')
    ap.add_argument('--load_iter', type=int, default=30000)
    ap.add_argument('--steps', type=int, default=3000,
                    help='每相机约 steps/219 次。位姿只有 219x6 个自由度且'
                         '高斯固定，3000 步足够收敛；不够就看落盘的收敛曲线')
    ap.add_argument('--pose_lr_rot', type=float, default=1e-4)
    ap.add_argument('--pose_lr_trans', type=float, default=3e-4)
    ap.add_argument('--lr_final_mult', type=float, default=0.01)
    ap.add_argument('--out', default=None, help='结果 json')
    # --quiet 是官方 train.py 自己加的，不在 ModelParams/PipelineParams 里，
    # 本脚本不走 train.py，所以在这里吞掉，让命令行保持一致的写法
    ap.add_argument('--quiet', action='store_true')
    known, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def main():
    cfg = parse()
    os.chdir(REPO)
    import torch
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    import pose_noise
    import pose_opt

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args(sys.argv[1:])
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    dump = os.path.join(os.path.abspath(args.model_path), 'probe_noise.json')
    pose_noise.patch_colmap_reader(cfg.rot_deg, cfg.trans_ratio,
                                   cfg.noise_seed, pose_noise.SPLIT_TRAIN,
                                   dump)

    gaussians = GaussianModel(dataset.sh_degree)
    # shuffle=False：本脚本自己按序抽相机，不需要 Scene 打乱
    scene = Scene(dataset, gaussians, load_iteration=cfg.load_iter,
                  shuffle=False)
    n_frozen = 0
    for name in GAUSSIAN_PARAMS:
        getattr(gaussians, name).requires_grad_(False)
        n_frozen += 1
    print('[probe] 已冻结 {} 组高斯参数，{} 个高斯'.format(
        n_frozen, gaussians.get_xyz.shape[0]))

    cams = scene.getTrainCameras()
    delta = pose_opt.CameraPoseDelta(
        [c.uid for c in cams], [c.image_name for c in cams]).cuda()
    opt = torch.optim.Adam([
        dict(params=[delta.w], lr=cfg.pose_lr_rot, base_lr=cfg.pose_lr_rot),
        dict(params=[delta.t], lr=cfg.pose_lr_trans,
             base_lr=cfg.pose_lr_trans),
    ], eps=1e-15)
    print('[probe] 只优化位姿：{} 个相机 x 6 自由度，{} 步'.format(
        len(cams), cfg.steps))

    run(cfg, dataset, pipe, gaussians, cams, delta, opt, dump, args)


def run(cfg, dataset, pipe, gaussians, cams, delta, opt, dump, args):
    import json
    import math
    import random
    import torch
    import render_pose as rp
    from utils.loss_utils import l1_loss

    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                      dtype=torch.float32, device='cuda')
    pool, curve = [], []
    for it in range(1, cfg.steps + 1):
        if not pool:
            pool = list(range(len(cams)))
            random.shuffle(pool)
        cam = cams[pool.pop()]
        out = rp.render_with_delta(cam, gaussians, pipe, bg, delta,
                                   exact_sh=True, force_precomp=True)
        gt = cam.original_image.cuda()
        loss = l1_loss(out['render'], gt)
        loss.backward()
        mult = (cfg.lr_final_mult + (1 - cfg.lr_final_mult)
                * 0.5 * (1 + math.cos(math.pi * it / cfg.steps)))
        for g in opt.param_groups:
            g['lr'] = g['base_lr'] * mult
        opt.step()
        opt.zero_grad(set_to_none=True)
        # 高斯被冻结，但 grad 可能由 precomp 路径挂上残留，清掉防止误用
        gaussians._xyz.grad = None
        if it % 200 == 0 or it == cfg.steps:
            with torch.no_grad():
                m = delta.magnitude()
            rd = float(m['rot_deg_mean'])
            curve.append(dict(iter=it, rot_deg_mean=rd,
                              loss=float(loss.item())))
            print('[probe] it={:5d} loss={:.5f} 已学到的旋转增量 '
                  'mean={:.4f} 度'.format(it, float(loss.item()), rd))

    resid = residual(delta, dump)
    verdict = ('高斯吸收' if resid < 0.05 else
               '光度极限' if resid > 0.09 else '各占一半')
    print('\n[probe] === 残余旋转 mean = {:.4f} 度 (联合优化基准 0.1164) '
          '==> 判定：{} ==='.format(resid, verdict))
    res = dict(resid_rot_deg_mean=resid, verdict=verdict,
               baseline_joint_opt=0.1164, steps=cfg.steps, curve=curve)
    if cfg.out:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         '..', cfg.out)
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        with open(os.path.abspath(p), 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print('[probe] 写入', os.path.abspath(p))


def residual(delta, dump):
    """注入的噪声 + 学到的增量 = 残余。按 image_name 对齐，绝不用 uid。

    per_cam 存的是 R_clean/R_noisy 矩阵（不是 w 向量），残余的算法连同坐标
    约定转换在 pose_residual.residual_one 里已经写对且自核对过（最大差
    3.89e-15 度），这里直接复用，不重写第二份。
    """
    import json
    import numpy as np
    from pose_residual import residual_one
    with open(dump, 'r', encoding='utf-8') as f:
        noise = json.load(f)['per_cam']
    learned = delta.dump_per_cam()
    angs, pres = [], []
    for name, rec in noise.items():
        if name not in learned:
            raise SystemExit('[probe] {} 不在学到的增量里，对齐失败'.format(name))
        lr = learned[name]
        res_rot, _res_t, pre_rot, _pre_t = residual_one(
            rec['R_clean'], rec['T_clean'], rec['R_noisy'], rec['T_noisy'],
            lr['w'], lr['t'])
        angs.append(res_rot)
        pres.append(pre_rot)
    a, p = np.asarray(angs), np.asarray(pres)
    print('[probe] 对齐 {} 个相机 | 注入 mean={:.4f} | 残余 mean={:.4f} '
          'p95={:.4f} max={:.4f}'.format(len(angs), p.mean(), a.mean(),
                                         np.percentile(a, 95), a.max()))
    return float(a.mean())


if __name__ == '__main__':
    main()
