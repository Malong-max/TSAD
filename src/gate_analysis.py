# -*- coding: utf-8 -*-
"""门控的可观测性分析：门控会不会把位姿的某些自由度整个拦死？

== 这个分析为什么必要 ==
深度门控把权重压在深度不连续处。但位姿有 6 个自由度，每个自由度对应
图像上一种特定的运动场 J_ξ(u)。如果被保留的像素恰好集中在图像某一块
（比如只剩前景物体轮廓），那么某些自由度在这些像素上几乎不产生运动 ——
这个自由度就**无法被观测**，优化器对它只能随机游走。

位姿梯度 g_ξ = Σ_u w(u) · r(u) · ∇I(u)ᵀ · J_ξ(u)。
定义加权 Fisher 矩阵（Gauss-Newton 近似的 Hessian）：
    H = Σ_u w(u) · [∇I(u)ᵀ J_ξ(u)]ᵀ [∇I(u)ᵀ J_ξ(u)]     (6x6)
H 的条件数 cond(H) = λ_max/λ_min 就是可观测性的直接度量：
cond 爆掉说明某个方向的曲率被抹平，那个自由度失控。

这不是纸上推演。它给出一条**可测的失效判据**，也决定门控要不要加 floor：
floor>0 让全图保留一点权重，正是为了保住可观测性。floor 该取多少，
应该由 cond(H) 决定，而不是随手写个 0.02。

判据（跑前写死）：
  O1  gated 的 cond(H) < vanilla 的 10 倍     => 门控没有毁掉可观测性
  O2  floor=0 时 cond 显著恶化（>O1 阈值），floor=0.02 时不恶化
      => 证明 floor 这个设计不是凑数的
O2 若不成立（floor=0 也没事），那就该把 floor 去掉，让方法更干净。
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
from depth_gate import depth_gate, sobel

MODEL = 'output/pose_s0_r0'


def pixel_jacobian(depth, fx, fy, cx, cy):
    """每像素的 se3 运动场雅可比 J_ξ(u)，形状 (2, 6, H, W)。

    相机系点 X=(x,y,z)，投影 u=fx*x/z+cx, v=fy*y/z+cy。
    对 se3 增量 ξ=(ω,ν)（左乘在相机位姿上）有 Ẋ = ω×X + ν，故
        du/dξ = [fx/z, 0, -fx*x/z²; 0, fy/z, -fy*y/z²] · [ -[X]× | I ]
    x,y 由像素坐标反投影得到。

    == depth 参数必须是真实深度 z，不是光栅器的输出 ==
    官方光栅器返回的是 **invdepths（逆深度 1/z）**，只是在
    gaussian_renderer/__init__.py 里被命名为 depth_image。调用方须先取倒数。
    （depth_gate 不受影响：|∇ρ|/ρ 恒等于 |∇z|/z，实测两者门控差 1.97e-4，
    纯属 Sobel 离散化残差。但这里的雅可比里 z 是显式出现的，喂错就全错。）
    """
    d = depth.reshape(1, 1, *depth.shape[-2:])
    H, W = d.shape[-2:]
    vs, us = torch.meshgrid(torch.arange(H, device=d.device, dtype=d.dtype),
                            torch.arange(W, device=d.device, dtype=d.dtype),
                            indexing='ij')
    z = d[0, 0].clamp(min=1e-3)
    x = (us - cx) / fx * z
    y = (vs - cy) / fy * z
    zi = 1.0 / z
    # dπ/dX 的三列
    a = torch.stack([fx * zi, torch.zeros_like(z), -fx * x * zi * zi])   # du
    b = torch.stack([torch.zeros_like(z), fy * zi, -fy * y * zi * zi])   # dv
    # [-[X]× | I] 作用：ω 部分是 -[X]×，ν 部分是 I
    J = torch.zeros(2, 6, H, W, device=d.device, dtype=d.dtype)
    X = torch.stack([x, y, z])
    for r, row in enumerate((a, b)):
        # ω 部分：∂(row·(ω×X))/∂ω = X × row（**不是** row × X）。
        # 一开始写成 row×X，数值微分给出相对误差恰好 2.00 —— 整体反号，
        # 正是叉乘反交换律的特征。这种"恰好 2 倍"的信号要认出来。
        J[r, 0] = X[1] * row[2] - X[2] * row[1]
        J[r, 1] = X[2] * row[0] - X[0] * row[2]
        J[r, 2] = X[0] * row[1] - X[1] * row[0]
        J[r, 3:6] = row
    return J


def to_z(invdepth, dmin=1e-4):
    """光栅器输出的逆深度转真实深度。空像素处 invdepth=0，会给出无穷远，
    故先钳一个下限；这些像素的 ∇I 也接近 0，对 Fisher 矩阵贡献可忽略。"""
    return 1.0 / invdepth.clamp(min=dmin)


def fisher(img, depth, w, fx, fy, cx, cy, crop=40):
    """加权 Fisher 矩阵 H (6x6)，见模块 docstring 的公式。depth 须是真实深度。"""
    g = img.mean(0, keepdim=True)[None]
    gx, gy = sobel(g)
    J = pixel_jacobian(depth, fx, fy, cx, cy)
    c = crop
    gx, gy = gx[0, 0, c:-c, c:-c], gy[0, 0, c:-c, c:-c]
    J = J[:, :, c:-c, c:-c]
    # s = ∇Iᵀ J，形状 (6, H', W')
    s = gx[None] * J[0] + gy[None] * J[1]
    ww = (torch.ones_like(gx) if w is None else w[0, c:-c, c:-c])
    sf = s.reshape(6, -1).double()
    return (sf * ww.reshape(1, -1).double()) @ sf.T


def cond_of(H):
    """条件数。用对称特征值分解，比 svd 稳且能看到负特征值（数值病态的信号）。

    H 的 6 个自由度量纲不同（旋转是 rad，平移是场景单位），直接算 cond 会
    混进量纲因子。故先做对角归一化 H -> D^{-1/2} H D^{-1/2}，让对角线全为 1，
    这样条件数只反映**方向间的相关性**，与单位选择无关。
    """
    d = torch.diagonal(H).clamp(min=1e-30)
    Hn = H / torch.sqrt(d)[:, None] / torch.sqrt(d)[None, :]
    ev = torch.linalg.eigvalsh(Hn)
    lo = float(ev[0].clamp(min=1e-30))
    return float(ev[-1]) / lo, [float(x) for x in ev]


def run(a):
    g, cams, pipe = S.setup(MODEL)
    bg = torch.zeros(3, device='cuda')
    S._props(type(g))
    from gaussian_renderer import render
    rows = []
    for i, cam in enumerate(cams[:a.limit]):
        idx = S.cull(cam, g, a.margin)
        with S.Subset(g, idx), torch.no_grad():
            out = render(cam, g, pipe, bg)
        im = out['render'].clamp(0, 1)
        inv = out['depth']          # 逆深度（官方命名有误导性）
        dep = to_z(inv)             # 雅可比要真实深度
        W = int(cam.image_width)
        fx = W / (2.0 * np.tan(float(cam.FoVx) * 0.5))
        fy = int(cam.image_height) / (2.0 * np.tan(float(cam.FoVy) * 0.5))
        cx, cy = W * 0.5, int(cam.image_height) * 0.5
        r = dict(view=cam.image_name)
        # 门控喂 dep 或 inv 结果等价（恒等式已验证），喂 dep 是为了语义一致
        raw = depth_gate(dep, a.tau, a.beta, smooth=a.smooth)
        for name, w in [('vanilla', None),
                        ('gated_f0', raw),
                        ('gated', raw.clamp(min=a.floor))]:
            H = fisher(im, dep, w, fx, fy, cx, cy, a.crop)
            cnd, ev = cond_of(H)
            r[name + '_cond'] = cnd
            r[name + '_wmean'] = 1.0 if w is None else float(w.mean())
        rows.append(r)
        print('  [{:2d}] {} cond vanilla={:.1f} gated={:.1f} '
              'gated(floor=0)={:.1f}  w={:.3f}'
              .format(i + 1, r['view'], r['vanilla_cond'], r['gated_cond'],
                      r['gated_f0_cond'], r['gated_wmean']), flush=True)
    return rows


def judge(rows, ratio=10.0):
    def m(k):
        return float(np.mean([r[k] for r in rows]))
    j = {k: m(k) for k in ('vanilla_cond', 'gated_cond', 'gated_f0_cond',
                           'gated_wmean')}
    j['O1_pass'] = bool(j['gated_cond'] < ratio * j['vanilla_cond'])
    j['O2_pass'] = bool(j['gated_f0_cond'] >= ratio * j['vanilla_cond'])
    return j


def main():
    ap = argparse.ArgumentParser()
    for k, v in [('limit', 8), ('crop', 40), ('smooth', 0)]:
        ap.add_argument('--' + k, type=int, default=v)
    for k, v in [('tau', 0.05), ('beta', 0.02), ('floor', 0.02),
                 ('margin', 200.0)]:
        ap.add_argument('--' + k, type=float, default=v)
    ap.add_argument('--out', default='results/gate_analysis.json')
    a = ap.parse_args()
    rows = run(a)
    j = judge(rows)
    print('cond: vanilla={:.1f}  gated={:.1f}  gated(floor=0)={:.1f}'
          .format(j['vanilla_cond'], j['gated_cond'], j['gated_f0_cond']))
    print('O1 门控未毁掉可观测性 (gated<10x vanilla) => {}'.format(j['O1_pass']))
    print('O2 floor 是必要的 (floor=0 时恶化) => {}'.format(j['O2_pass']))
    print('注：O2 不成立说明 floor 可以去掉，那是让方法更干净，不是坏消息。')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(cfg=vars(a), rows=rows, judge=j),
              open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('已写出', a.out)


if __name__ == '__main__':
    main()
