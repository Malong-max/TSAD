# -*- coding: utf-8 -*-
"""深度门控位姿优化的对比实验（主表用）。

三组同超参、同迭代数，唯一差别是位姿损失的权重：
  vanilla  普通 L1                      （基线，等价于 se3_testopt）
  gated    深度门控 L1                  （本文方法）
  gradmask 图像梯度幅值加权 L1          （朴素对照，证明"门控"不能只看图像）

gradmask 这一组是必须的：如果只按图像梯度加权就有同样效果，那"用深度"
就不是贡献。它会同时放大阴影边缘和几何边缘，预期**不如** gated。

== 实验设定：必须先扰动位姿，否则判据全废 ==
最初的写法是相机停在真值位姿上、只污染图像，看谁漂得少。那个设定不可用：
真值位移是零，"什么都不做"就是最优解，G1（rot 更小）可以靠不优化白拿，
而 G2 用污染图的 PSNR 会惩罚"正确拒绝追阴影"的一方 —— 两条判据同时失效。
（shadow_bias.py 用那个设定是对的，它验证的是偏置量本身。）

改为标准的位姿恢复设定：
  1. 给每个 view 注入已知扰动 p_gt（默认 0.05deg + 0.003），相机起始是错的
  2. 图像叠合成阴影 —— 优化器只看得到被污染的观测
  3. 优化残差增量 q，指标看 dT_q @ dT_gt 距单位变换还有多远（残差位姿误差）
  4. PSNR 一律对**干净图**算，而 loss 对**污染图**算
"污染输入、干净评估"是这个实验有意义的前提。不做 best-by-PSNR 挑选，
只取最后一步 —— 按干净 PSNR 挑迭代会泄漏测试时拿不到的信息。

判据（跑前写死）：
  G1  gated 残差 rot 误差 < vanilla 的 0.7 倍     => 门控确实抑制了污染
  G2  gated 干净 PSNR >= vanilla - 0.05 dB       => 抑制不是靠"什么都不优化"
  G3  gated 优于 gradmask（rot 更小且 PSNR 不低）=> 深度信号不可替代
现在"不优化"会让残差误差停在整个扰动量上，拿不到 G1，自欺的路被堵死。

第四组 gated_conf 是在 gated 之上乘 alpha 置信度（深度图在半透明高斯堆叠处
有伪不连续，门控信任它们等于放大噪声）。它是**消融项**而非主方法：
  G4  gated_conf 的 rot <= gated 的 rot  => 置信度这一项有用，应当保留
G4 不成立就把它从方法里删掉，只留 gated —— 少一个超参是好事，不是坏事。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'gaussian-splatting'))

import se3_testopt as S
from depth_gate import depth_gate, alpha_map, confidence
from shadow_bias import soft_shadow

MODEL = 'output/pose_s0_r0'
MODES = ['vanilla', 'gated', 'gated_conf', 'gradmask']


def img_grad_weight(gt):
    """朴素对照：按图像梯度幅值加权，归一到 (0,1]。

    这会同时放大阴影边缘与几何边缘 —— 正是它不该管用的原因。
    """
    g = gt.mean(0, keepdim=True)[None]
    from depth_gate import sobel
    gx, gy = sobel(g)
    m = torch.sqrt(gx * gx + gy * gy + 1e-12)[0]
    return (m / m.max().clamp(min=1e-8)).detach()


def make_weight(mode, gt, depth, tau, beta, smooth, alpha=None,
                amin=0.75, abeta=0.05):
    if mode == 'vanilla':
        return None
    if mode == 'gradmask':
        return img_grad_weight(gt)
    if mode in ('gated', 'gated_conf'):
        w = depth_gate(depth, tau, beta, smooth=smooth)
        if mode == 'gated_conf':
            # 乘上 alpha 置信度：深度图在半透明堆叠处的伪不连续会被压掉
            w = w * confidence(alpha, amin, abeta)
        return w
    raise ValueError(mode)


def make_perturb(seed, rot_deg, trans):
    """每个 view 一个固定随机方向、固定模长的 se3 扰动（可复现）。

    方向随机是必要的：固定方向会让某个方法碰巧在那个方向上占便宜。
    模长固定则保证各 view 的难度一致，rot 误差可以直接平均。
    """
    rs = np.random.RandomState(1000 + seed)
    w = rs.randn(3)
    w = w / (np.linalg.norm(w) + 1e-12) * (rot_deg * np.pi / 180.0)
    v = rs.randn(3)
    v = v / (np.linalg.norm(v) + 1e-12) * trans
    return torch.tensor(np.concatenate([w, v]), dtype=torch.float32,
                        device='cuda')


def residual(q, dR_gt, dt_gt):
    """优化器解出 q 后，残差变换 = dT_q @ dT_gt，越接近单位变换越好。

    返回 (残差旋转角 deg, 残差平移模)。注意不是直接看 ‖q + p_gt‖ ——
    se3 不是交换群，两个增量的复合要在矩阵上做。

    角度**不能**用 acos((tr R - 1)/2)：在单位矩阵附近 acos 病态。实测 0.05deg
    的扰动用 acos+float32 算出 0.04846deg，偏 3%，而方法间差异可能就在这个
    量级。改用反对称部分 asin（小角度下良态）并升到 float64，实测 0.05deg
    的扰动回算为 0.0500000deg。
    """
    dR_q, dt_q = S.se3_exp(q)
    R = (dR_q @ dR_gt).double()
    t = dR_q @ dt_gt + dt_q
    a = torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) * 0.5
    s = a.norm().clamp(max=1.0)                        # = sin(theta)
    c = ((torch.diagonal(R).sum() - 1.0) * 0.5).clamp(-1.0, 1.0)
    # atan2 在全区间都良态，小角度时由 s 主导、大角度时由 c 兜住
    return float(torch.atan2(s, c) * 180.0 / np.pi), float(t.norm())


def optimize(cam, g, pipe, bg, mode, gt_clean, gt_dirty, p_gt,
             iters=300, lr=1e-4, crop=40,
             tau=0.05, beta=0.02, smooth=0, floor=0.02,
             amin=0.75, abeta=0.05):
    """相机从 p_gt 扰动位姿出发，只看污染图优化 se3，按干净图评估。

    权重只作用于**位姿更新**的损失。高斯参数在本实验中冻结，所以这里
    看到的就是纯位姿效应，不掺杂外观拟合 —— 责任分离在这个设定下天然成立。
    指标一律走 MovedCam 真实相机移动，不用高斯侧代理（se3_testopt 的教训）。
    """
    c = crop
    dR_gt, dt_gt = S.se3_exp(p_gt)
    cam_p = S.MovedCam(cam, dR_gt, dt_gt)   # 起始的错位相机

    def clean_psnr(q=None):
        """对干净图算 PSNR。q=None 表示停在扰动位姿不动。"""
        with torch.no_grad():
            mc = cam_p if q is None else S.MovedCam(cam_p, *S.se3_exp(q))
            im = S.render_with(mc, g, pipe, bg).clamp(0, 1)
            return S.psnr_t(im[:, c:-c, c:-c], gt_clean[:, c:-c, c:-c])

    # 权重用**零增量下**的渲染深度算一次后固定：位姿在优化中只动千分之一度，
    # 深度几乎不变；每步重算会让权重跟着位姿漂，引入二阶耦合且更慢。
    # 深度取自**扰动位姿**下的渲染 —— 测试时只有错位相机可用，拿真值位姿的
    # 深度算门控等于偷看答案。0.05deg 下深度图差异远小于门控带宽，不影响结论。
    with torch.no_grad():
        from gaussian_renderer import render
        out0 = render(cam_p, g, pipe, bg)
        al = (alpha_map(cam_p, g, pipe, render)
              if mode == 'gated_conf' else None)
        w = make_weight(mode, gt_dirty, out0.get('depth'), tau, beta, smooth,
                        al, amin, abeta)
    if w is not None:
        w = w.clamp(min=floor).detach()

    p0 = clean_psnr()
    r0, t0 = residual(torch.zeros(6, device='cuda'), dR_gt, dt_gt)
    se3 = torch.zeros(6, device='cuda', requires_grad=True)
    opt = torch.optim.Adam([se3], lr=lr)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99)
    for _ in range(iters):
        dR, dt = S.se3_exp(se3)
        im = S.render_with(cam_p, g, pipe, bg, dR, dt)
        # loss 只看得到污染图
        d = torch.abs(im[:, c:-c, c:-c] - gt_dirty[:, c:-c, c:-c])
        if w is None:
            loss = d.mean()
        else:
            ww = w[:, c:-c, c:-c]
            loss = (ww * d).sum() / (ww.sum() * d.shape[0] + 1e-8)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    # 取最后一步，不按干净 PSNR 挑 —— 那是测试时拿不到的信息
    q = se3.detach()
    rot, trans = residual(q, dR_gt, dt_gt)
    p1 = clean_psnr(q)
    return dict(view=cam.image_name, before=p0, after=p1,
                gain=p1 - p0, rot_deg=rot, trans=trans,
                rot0=r0, trans0=t0,
                wmean=float(w.mean()) if w is not None else 1.0)


def run(a):
    g, cams, pipe = S.setup(MODEL)
    bg = torch.zeros(3, device='cuda')
    S._props(type(g))
    cams = cams[:a.limit]
    rows = {m: [] for m in MODES}
    for i, cam in enumerate(cams):
        H, W = int(cam.image_height), int(cam.image_width)
        gt_clean = cam.original_image.cuda().clamp(0, 1).detach()
        # 所有模式面对**同一张**带阴影的图、**同一个**扰动，唯一变量是权重
        mult = torch.from_numpy(
            soft_shadow(H, W, a.frac, a.atten, a.blur, seed=i)).cuda()[None]
        gt_dirty = (gt_clean * mult).clamp(0, 1).detach()
        p_gt = make_perturb(i, a.rot0, a.trans0)
        idx = S.cull(cam, g, a.margin)
        for m in MODES:
            with S.Subset(g, idx):
                r = optimize(cam, g, pipe, bg, m, gt_clean, gt_dirty, p_gt,
                             a.iters, a.lr, a.crop,
                             a.tau, a.beta, a.smooth, a.floor,
                             a.amin, a.abeta)
            rows[m].append(r)
            print('  [{:2d}/{:2d}] {:9s} {} {:.4f}->{:.4f} ({:+.4f}) '
                  'rot {:.4f}->{:.4f} w={:.3f}'
                  .format(i + 1, len(cams), m, r['view'], r['before'],
                          r['after'], r['gain'], r['rot0'], r['rot_deg'],
                          r['wmean']),
                  flush=True)
    return rows


def judge(rows):
    def a(m, f):
        return float(np.mean([r[f] for r in rows[m]]))
    j = {m + '_rot': a(m, 'rot_deg') for m in MODES}
    j.update({m + '_after': a(m, 'after') for m in MODES})
    j['rot0'] = a(MODES[0], 'rot0')        # 起始扰动量，三组相同
    j['before'] = a(MODES[0], 'before')    # 扰动位姿下的干净 PSNR，三组相同
    j['G1_pass'] = bool(j['gated_rot'] < 0.7 * j['vanilla_rot'])
    j['G2_pass'] = bool(j['gated_after'] >= j['vanilla_after'] - 0.05)
    j['G3_pass'] = bool(j['gated_rot'] < j['gradmask_rot']
                        and j['gated_after'] >= j['gradmask_after'] - 0.05)
    # G4 是消融判据，不进 passed —— 主方法成立与否不取决于这个可选项
    j['G4_pass'] = bool(j['gated_conf_rot'] <= j['gated_rot'])
    j['passed'] = bool(j['G1_pass'] and j['G2_pass'] and j['G3_pass'])
    return j


def main():
    ap = argparse.ArgumentParser()
    for k, v in [('iters', 300), ('crop', 40), ('limit', 8), ('blur', 25),
                 ('smooth', 0)]:
        ap.add_argument('--' + k, type=int, default=v)
    for k, v in [('lr', 3e-4), ('margin', 200.0), ('frac', 0.30),
                 ('atten', 0.55), ('tau', 0.05), ('beta', 0.02),
                 ('floor', 0.02), ('rot0', 0.05), ('trans0', 0.003),
                 ('amin', 0.75), ('abeta', 0.05)]:
        ap.add_argument('--' + k, type=float, default=v)
    ap.add_argument('--out', default='results/gated_pose.json')
    a = ap.parse_args()
    rows = run(a)
    j = judge(rows)
    print('起始扰动 rot={:.4f}deg  扰动位姿干净 PSNR={:.4f}'
          .format(j['rot0'], j['before']))
    for m in MODES:
        print('{:9s} 残差 rot={:.4f}  干净 PSNR={:.4f}'
              .format(m, j[m + '_rot'], j[m + '_after']))
    print('G1 gated<0.7*vanilla => {}'.format(j['G1_pass']))
    print('G2 gated PSNR 不低于 vanilla-0.05 => {}'.format(j['G2_pass']))
    print('G3 gated 优于 gradmask => {}'.format(j['G3_pass']))
    print('G4 (消融) alpha 置信度有用 => {}'.format(j['G4_pass']))
    print('=> 主判据 {}'.format('通过' if j['passed'] else '不通过'))
    if not j['G4_pass']:
        print('   G4 不通过 => 从方法里删掉 alpha 置信度项，少两个超参')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(cfg=vars(a), rows=rows, judge=j),
              open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('已写出', a.out)


if __name__ == '__main__':
    main()
