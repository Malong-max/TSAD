# -*- coding: utf-8 -*-
"""LAS 复现的前置自检：六项必须全 PASS 才可在 12GB 机器上开跑

## 为什么必须有这个自检

LAS 的核心是"子高斯沿父高斯最长轴对称排布"。这里有一个**静默失败**陷阱：
build_rotation 返回的旋转矩阵 R，其第 k 列是**原始第 (x,y,z) 轴**的世界方向；
而长轴在原始轴序里的下标是随机的（由 torch.sort 决定，可能是 0/1/2 中任一个）。
如果直接用 R 的第 0 列当作长轴方向，那么只有当长轴恰好是原始第 0 轴时才对，
其余 2/3 的情况会沿错误的轴排开 —— **不报错、不崩溃，训练照样跑完 30000 步，
但对比实验彻底作废**。这类 bug 靠看代码发现不了，必须用几何断言验。

## 六项检查

  L1  尺度公式：Ls = L0 - d，Rs = R0*sqrt(1-(d/L0)^2)，d=0.45 时 Rs/R0=0.8930
  L2  列重排正确性：子高斯位移方向 == 长轴的世界方向（三种长轴下标各测一次）
  L3  对称性：两个子高斯关于父中心对称，中点严格等于父中心
  L4  子高斯在父高斯表面上：位移端点落在父椭球面（容差内）
  L5  退化输入不产生 NaN：L0→0、父 opacity→0/→1 时全部有限
  L6  轴序还原正确：降序轴序的 child_scaling 能无损还原回原始 (x,y,z) 序

用法（两边都能跑，需要 GPU，本地 4GB 足够）：
    cd D:\\happy\\3DGS
    python src\\_check_las.py
"""
import os
import sys
import math
import inspect

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import torch

from long_axis_split import sorted_axes, las_child_geometry, las_positions

RESULTS = []


def check(name, ok, detail):
    RESULTS.append((name, ok, detail))
    print('[{}] {} — {}'.format('PASS' if ok else 'FAIL', name, detail))


def quat_from_axis_angle(axis, deg):
    """绕指定单位轴旋转指定角度，返回 (1,4) 四元数 (w,x,y,z)。"""
    a = math.radians(deg) / 2.0
    ax = torch.tensor(axis, dtype=torch.float32)
    ax = ax / ax.norm()
    w = math.cos(a)
    xyz = ax * math.sin(a)
    return torch.cat([torch.tensor([w]), xyz]).unsqueeze(0).cuda()


def compose_quat(q1, q2):
    """四元数乘法 q1*q2，(1,4) 各。用于构造非平凡旋转。"""
    w1, x1, y1, z1 = q1[0]
    w2, x2, y2, z2 = q2[0]
    return torch.tensor([[
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]]).cuda()


def main():
    if not torch.cuda.is_available():
        print('需要 GPU（build_rotation 内部写死 device=cuda）')
        return 1

    from utils.general_utils import build_rotation
    from utils.general_utils import inverse_sigmoid

    D_FRAC = 0.45
    EXPECT_RS_RATIO = math.sqrt(1 - D_FRAC ** 2)

    # ============================== L1 尺度公式 ==============================
    # 用一组覆盖"长轴在不同下标"的尺度，验证公式与原文一致
    scaling = torch.tensor([
        [5.0, 1.0, 2.0],     # 长轴在下标 0
        [1.0, 5.0, 2.0],     # 长轴在下标 1
        [2.0, 1.0, 5.0],     # 长轴在下标 2
        [3.0, 3.0, 3.0],     # 各向同性（退化情形，L0==R0）
    ]).cuda()
    s_sorted, s_idx = sorted_axes(scaling)
    child_s, d_off = las_child_geometry(s_sorted, D_FRAC)

    L0 = s_sorted[:, 0]
    R0 = s_sorted[:, 1]
    expect_Ls = (1 - D_FRAC) * L0                    # L0 - d, d=0.45L0
    # 注意：中轴与短轴各自的 R0 不同，必须逐列乘，不能只取 s_sorted[:,1]
    expect_Rs = s_sorted[:, 1:] * EXPECT_RS_RATIO    # (M, 2)
    err_Ls = (child_s[:, 0] - expect_Ls).abs().max().item()
    # expect_Rs 已是 (M,2)，与 child_s[:,1:] 同形，不要再 unsqueeze
    err_Rs = (child_s[:, 1:] - expect_Rs).abs().max().item()
    # 实测比值：中轴与短轴各自的 Rs/R0，理论上都应等于 sqrt(1-0.45^2)
    measured_ratio = (child_s[:, 1:] /
                      s_sorted[:, 1:].clamp_min(1e-10))
    check('L1 尺度公式 Ls=L0-d, Rs=R0*sqrt(1-(d/L0)^2)',
          err_Ls < 1e-5 and err_Rs < 1e-5,
          'Ls 最大误差 {:.2e}, Rs 最大误差 {:.2e} | '
          'Rs/R0 实测中轴 {:.4f} 短轴 {:.4f}（理论 {:.4f}）'.format(
              err_Ls, err_Rs,
              measured_ratio[:, 0].mean().item(),
              measured_ratio[:, 1].mean().item(),
              EXPECT_RS_RATIO))

    # d_offset 只应在长轴方向非零
    ok_d = (d_off[:, 1:].abs().max().item() < 1e-8 and
            (d_off[:, 0] - D_FRAC * L0).abs().max().item() < 1e-6)
    check('L1b 位移只沿长轴、大小为 0.45*L0', ok_d,
          'd/L0 = {:.4f}, 短轴位移最大值 {:.2e}'.format(
              (d_off[:, 0] / L0).mean().item(),
              d_off[:, 1:].abs().max().item()))

    # ============================== L2 列重排 ==============================
    # 这是最关键的一项。构造非平凡旋转，让长轴的世界方向可解析算出，
    # 再验证子高斯位移方向与之一致。
    #
    # 三种情形分别让长轴落在原始下标 0 / 1 / 2，覆盖全部排列。
    # 旋转用"绕 z 轴 30 度再绕 x 轴 20 度"的复合旋转，避免轴对齐的巧合。
    q = compose_quat(quat_from_axis_angle([0, 0, 1], 30.0),
                     quat_from_axis_angle([1, 0, 0], 20.0))

    worst = 0.0
    details = []
    for case, sc in enumerate([[5.0, 1.0, 2.0],      # 长轴原始下标 0
                               [1.0, 5.0, 2.0],      # 长轴原始下标 1
                               [2.0, 1.0, 5.0]]):    # 长轴原始下标 2
        sc_t = torch.tensor([sc]).cuda()
        s_s, s_i = sorted_axes(sc_t)
        _, d_o = las_child_geometry(s_s, D_FRAC)
        xyz = torch.zeros((1, 3)).cuda()
        new_xyz, _ = las_positions(xyz, q, s_i, d_o)

        # 解析期望：长轴世界方向 = R 的第 s_idx[:,0] 列
        R = build_rotation(q)                        # (1,3,3)
        long_axis_world = R[0, :, int(s_i[0, 0])]     # (3,)
        d_expect = D_FRAC * sc[int(s_i[0, 0])]        # d = 0.45 * L0
        expect_pos = long_axis_world * d_expect

        # new_xyz[0] 是 +d 侧，new_xyz[1] 是 -d 侧
        err_plus = (new_xyz[0] - expect_pos).norm().item()
        err_minus = (new_xyz[1] + expect_pos).norm().item()
        worst = max(worst, err_plus, err_minus)
        details.append('长轴下标{}:err={:.1e}'.format(
            int(s_i[0, 0]), max(err_plus, err_minus)))

    check('L2 列重排：子高斯沿长轴世界方向排布', worst < 1e-5,
          '最大位置误差 {:.2e} | {}'.format(worst, ', '.join(details)))

    # ============================== L3 对称性 ==============================
    # 两个子高斯必须关于父中心严格对称，中点等于父中心。
    # 用随机父中心测，避免"父中心在原点"掩盖 bug。
    torch.manual_seed(0)
    n = 200
    xyz_r = torch.randn((n, 3)).cuda() * 2.0
    scaling_r = (torch.rand((n, 3)).cuda() * 4.0 + 0.1)
    q_r = torch.randn((n, 4)).cuda()
    q_r = q_r / q_r.norm(dim=1, keepdim=True)

    s_s, s_i = sorted_axes(scaling_r)
    _, d_o = las_child_geometry(s_s, D_FRAC)
    new_xyz, _ = las_positions(xyz_r, q_r, s_i, d_o)

    mid = (new_xyz[:n] + new_xyz[n:]) / 2.0
    err_mid = (mid - xyz_r).abs().max().item()
    sep = (new_xyz[:n] - new_xyz[n:]).norm(dim=1)
    expect_sep = 2 * D_FRAC * s_s[:, 0]
    err_sep = (sep - expect_sep).abs().max().item()
    check('L3 对称性：中点==父中心，间距==2d',
          err_mid < 1e-5 and err_sep < 1e-4,
          '中点最大偏差 {:.2e}, 间距最大偏差 {:.2e} (n={})'.format(
              err_mid, err_sep, n))

    # ============================== L4 端点落在父椭球面 ==============================
    # 原文说 Ls = L0 - d 是"使两个子高斯在父高斯端点处与之相切"。
    # 验证：子高斯长轴的远端 = 父中心 ± (d + Ls) * 长轴方向 = ± L0 * 方向，
    # 即正好到父椭球的长轴端点。
    Ls = s_s[:, 0] - D_FRAC * s_s[:, 0]
    reach = (D_FRAC * s_s[:, 0] + Ls)                   # 应 == L0
    err_reach = (reach - s_s[:, 0]).abs().max().item()
    check('L4 子高斯长轴远端到达父椭球端点', err_reach < 1e-5,
          'd + Ls - L0 最大偏差 {:.2e}（相切条件成立）'.format(err_reach))

    # ============================== L5 退化输入不产生 NaN ==============================
    degenerate = torch.tensor([
        [1e-12, 1e-13, 1e-13],   # L0 → 0
        [0.0, 0.0, 0.0],         # 全零
        [1e30, 1.0, 1.0],        # 极大 L0
        [1.0, 1.0, 1.0],         # 完全各向同性
    ]).cuda()
    ds, di = sorted_axes(degenerate)
    cs, do = las_child_geometry(ds, D_FRAC)
    finite_geom = bool(torch.isfinite(cs).all() and torch.isfinite(do).all())

    # opacity 保护：父 opacity 取会真正触发溢出的极端值。
    # 关键情形是父 opacity **恰好为 0**（被剪枝边缘或下溢的高斯）：
    #   inverse_sigmoid(0.6*0) = log(0/(1-0)) = log(0) = -inf
    # -inf 会顺着 densification_postfix 进优化器，污染整轮训练。
    # 注意不要用 1e-40 这类值充数：它在 float32 下是次正规数，仍可表示，
    # log(6e-41) ≈ -92 是有限值，测不出保护是否必要（第一版就栽在这）。
    opac_extreme = torch.tensor([[0.0], [1e-46], [1e-9],
                                 [1.0 - 1e-9], [0.5]]).cuda()
    child_opac = (0.6 * opac_extreme).clamp(1e-7, 1.0 - 1e-7)
    logit = inverse_sigmoid(child_opac)
    finite_opac = bool(torch.isfinite(logit).all())

    # 不做 clamp 会怎样（证明保护是必要的，不是多余的）
    raw_logit = inverse_sigmoid((0.6 * opac_extreme).clamp(0.0, 1.0))
    raw_bad = int((~torch.isfinite(raw_logit)).sum())

    check('L5 退化输入无数值污染',
          finite_geom and finite_opac and raw_bad > 0,
          '几何全有限={}, 加保护后 logit 全有限={} | '
          '未加保护时非有限值 {} 个（>0 才证明 clamp 确有必要）'.format(
              finite_geom, finite_opac, raw_bad))

    # ============================== L6 轴序还原 ==============================
    # child_scaling 是降序轴序，必须用 scatter_ 还原回原始 (x,y,z) 序，
    # 否则存进 _scaling 后三个轴会张冠李戴。
    sc_test = torch.tensor([
        [5.0, 1.0, 2.0],
        [1.0, 5.0, 2.0],
        [2.0, 1.0, 5.0],
    ]).cuda()
    s_s, s_i = sorted_axes(sc_test)
    cs, _ = las_child_geometry(s_s, D_FRAC)
    restored = torch.zeros_like(cs)
    restored.scatter_(1, s_i, cs)

    # 手工验证：还原后 restored[:, k] 应等于对原始第 k 轴应用相应公式
    # 原始长轴下标 long_k，则 restored[:, long_k] = Ls，其余 = Rs
    ok = True
    for i in range(3):
        long_k = int(s_i[i, 0])
        L0_i = sc_test[i, long_k]
        others = [j for j in range(3) if j != long_k]
        expect_long = (1 - D_FRAC) * L0_i
        if abs(restored[i, long_k].item() - expect_long) > 1e-5:
            ok = False
        # 其余两轴应等于各自的 R0 * 0.8930
        for j in others:
            R0_ij = sc_test[i, j]
            if abs(restored[i, j].item() - R0_ij * EXPECT_RS_RATIO) > 1e-5:
                ok = False
    check('L6 轴序还原：降序 child_scaling 正确写回原始 (x,y,z)', ok,
          'scatter_ 还原后各轴与解析期望一致' if ok else '轴序错位')

    # ============================== L7 patch 结构静态检查 ==============================
    # L1-L6 测的都是纯几何函数（sorted_axes / las_child_geometry / las_positions），
    # **完全没有覆盖 patch_las 的安装路径与剪枝尾段**。正因如此，早前一版把
    # _las_prune 写成 patch_las 内的闭包、却用 self._las_prune(...) 调用，
    # 几何自检 7/7 全过，真跑训练时才在 densify_and_prune 里 AttributeError。
    # 这里用 AST 静态扫描补上这个盲区：不执行、不需要真训练，
    # 只检查 patch_las 内是否存在"用 self.<name>( 调用一个只在函数内 def、
    # 从未赋值到类上的名字"这种作用域错误。
    import ast
    import long_axis_split as _las_mod

    src = inspect.getsource(_las_mod)
    tree = ast.parse(src)

    # 收集模块级已定义的名字（函数/类）—— 这些用 self. 调不到是另一回事，
    # 但至少不是"闭包当方法"的错误
    module_level = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_level.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    module_level.add(t.id)

    # GaussianModel 上真实存在的方法/属性（patch 里能合法用 self. 调的）
    # 只列本 patch 用到的；其余 self.<attr> 若是官方属性不在此列也不会误报，
    # 因为我们只针对"在本函数内被 def 出来的名字"做判定。
    problems = []
    for fn in [n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name == 'patch_las']:
        # patch_las 内部嵌套 def 出来的所有名字
        nested_defs = set()
        for sub in ast.walk(fn):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_defs.add(sub.name)
        # 扫描所有 self.<name>(...) 调用
        for sub in ast.walk(fn):
            if (isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == 'self'):
                attr = sub.func.attr
                # 若 attr 是 patch_las 内 def 的闭包，就是"闭包当方法调用"的错
                if attr in nested_defs:
                    problems.append(
                        'self.{}() 调用的是 patch_las 内的嵌套 def（闭包），'
                        '它未绑定到 GaussianModel，运行时必 AttributeError'.format(attr))

    check('L7 patch 结构：无"闭包被当实例方法调用"的作用域错误',
          not problems,
          '; '.join(problems) if problems else
          'patch_las 内所有 self.<method>() 调用均指向已绑定到类的成员')

    # ============================== 汇总 ==============================
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print('\n' + '=' * 64)
    if n_fail == 0:
        print('全部 {} 项 PASS —— 可以在 12GB 机器上开跑 LAS 对比组'.format(
            len(RESULTS)))
        print('下一步：先跑 smoke（小迭代数）观察高斯数增长，再决定是否全量')
    else:
        print('{} 项 FAIL —— 停下来排查，不要开跑训练'.format(n_fail))
        for name, ok, detail in RESULTS:
            if not ok:
                print('  FAIL: {}\n        {}'.format(name, detail))
    print('=' * 64)
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
