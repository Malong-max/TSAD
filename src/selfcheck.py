# -*- coding: utf-8 -*-
"""本地自检：不需要 GPU、不需要数据集，验证纯逻辑正确性

在远程 12GB 机器上跑真实训练之前，先用这个脚本排除低级错误。
它只测四件事，全部可在 CPU 上完成：

  1. thin_combined 的四处改动在四项开关全关时，与官方 densify_and_split
     逐行等价（这是"base 组未被污染"的保证）
  2. 细长高斯确实被判出、定向分裂后短轴尺度不缩小
  3. eval_masked 的 patch 采样与指标计算不崩，且三区域协议一致
  4. 命令行参数解析正确（消融组合能映射到预期开关）

用法：
  python src/selfcheck.py            # 跑全部
  python src/selfcheck.py --only 2   # 只跑第 2 项

任何一项 FAIL 都不要上远程机器。
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

_PASS = []
_FAIL = []


def check(name, cond, detail=''):
    if cond:
        _PASS.append(name)
        print('  [PASS] {}'.format(name))
    else:
        _FAIL.append((name, detail))
        print('  [FAIL] {} {}'.format(name, detail))


# ---------------------------------------------------------------- 假模型

def _stub_cuda_exts():
    """为 simple_knn / diff_gaussian_rasterization 注入最小桩模块。

    仅用于让 `from scene.gaussian_model import GaussianModel`、
    `from gaussian_renderer import render` 这类 import 能通过，使逻辑测试
    在未编译 CUDA 扩展的机器上也能真实运行。

    桩函数被调用时立刻抛错 —— 宁可显式失败，也不要静默返回错误结果。
    真实的扩展已安装时（远程训练机）不会触发这里。
    """
    import types

    def _unavailable(name):
        def _f(*a, **kw):
            raise RuntimeError(
                '{} 是桩模块，本测试不应真正调用它'.format(name))
        return _f

    # --- simple_knn._C: distCUDA2 / SimpleKNN ---
    if 'simple_knn' not in sys.modules:
        mod = types.ModuleType('simple_knn')
        sub = types.ModuleType('simple_knn._C')
        for fn in ('distCUDA2', 'SimpleKNN'):
            setattr(sub, fn, _unavailable('simple_knn._C.' + fn))
        mod._C = sub
        sys.modules['simple_knn'] = mod
        sys.modules['simple_knn._C'] = sub

    # --- diff_gaussian_rasterization: 类需可实例化签名，方法调用即抛错 ---
    if 'diff_gaussian_rasterization' not in sys.modules:
        mod = types.ModuleType('diff_gaussian_rasterization')

        class _Settings(object):
            """GaussianRasterizationSettings 的桩：接受任意关键字参数"""
            def __init__(self, *a, **kw):
                pass

        class _Rasterizer(object):
            """GaussianRasterizer 的桩：构造不报错，渲染调用即抛错"""
            def __init__(self, *a, **kw):
                pass

            def __call__(self, *a, **kw):
                raise RuntimeError(
                    'GaussianRasterizer 是桩模块，本测试不应真正渲染')

            def markVisible(self, *a, **kw):
                raise RuntimeError(
                    'GaussianRasterizer.markVisible 是桩模块')

        mod.GaussianRasterizationSettings = _Settings
        mod.GaussianRasterizer = _Rasterizer
        sub = types.ModuleType('diff_gaussian_rasterization._C')
        sub.rasterize_gaussians = _unavailable('rasterize_gaussians')
        mod._C = sub
        sys.modules['diff_gaussian_rasterization'] = mod
        sys.modules['diff_gaussian_rasterization._C'] = sub


class FakeGaussians:
    """只实现 densify 路径用到的属性与方法，CPU 可跑"""

    def __init__(self, n, scaling, device=DEV):
        self._xyz = torch.zeros((n, 3), device=device)
        self._scaling = torch.log(scaling.to(device))
        self._rotation = torch.zeros((n, 4), device=device)
        self._rotation[:, 0] = 1.0
        self._features_dc = torch.zeros((n, 1, 3), device=device)
        self._features_rest = torch.zeros((n, 15, 3), device=device)
        self._opacity = torch.zeros((n, 1), device=device)
        self.tmp_radii = torch.zeros((n,), device=device)
        self.percent_dense = 0.01
        self.added = None
        self.pruned = None

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    def scaling_inverse_activation(self, x):
        return torch.log(x)

    def densification_postfix(self, new_xyz,fdc, fr, op, sc, rot, tr):
        self.added = dict(n=new_xyz.shape[0], scaling=torch.exp(sc))

    def prune_points(self, mask):
        self.pruned = int(mask.sum())


def make_grads(n, device=DEV, value=1.0):
    return torch.full((n, 1), value, device=device)


# ---------------------------------------------------------------- 测试 1

def test_equivalence():
    """四项开关全关时，组合 patch 必须与官方 densify_and_split 等价。

    关键：必须走**真实代码路径**（装上 patch 后调用被替换的方法），
    而不是在测试里重新实现一遍逻辑。上一版直接调 split_scaling /
    directional_std 去比"开关已关闭"的分支 —— 但这两个函数是无条件
    应用细长逻辑的，而组合版在 keep_short=False 时根本不会调用它们。
    拿错了对照物，于是必然 FAIL。
    """
    print('\n[1] 消融基准等价性（四开关全关 == 官方行为）')
    if DEV != 'cuda':
        print('  [SKIP] 需要 CUDA（组合 patch 内部硬编码 device=cuda）')
        return

    # 本测试是防止"ours 组静默等于 base 组"的唯一防线，不能因为本地
    # 没编译 CUDA 扩展就跳过。scene.gaussian_model 在 import 期依赖
    # simple_knn._C.distCUDA2，但本测试全程用 FakeGaussians，从不调用
    # create_from_pcd，因此 distCUDA2 永远不会被执行 —— 注入桩模块是
    # 安全的，且只为让 import 通过。远程机器已装好扩展时不会走到这里。
    _stub_cuda_exts()

    import thin_combined as tc
    from scene.gaussian_model import GaussianModel

    # 先存下官方原始方法，patch 之后就拿不到了
    orig_split = GaussianModel.densify_and_split

    torch.manual_seed(0)
    n = 200
    # 混合尺度：故意包含杆状(细长)与球状，确保 thin_all 里两种都有
    sc = torch.rand((n, 3), device=DEV) * 0.5 + 0.05
    sc[:20] = torch.tensor([0.02, 0.02, 0.40], device=DEV)   # 杆状
    extent = 1.0
    N = 2

    cfg_off = dict(thin_ratio=3.0, thin_grad_scale=1.0,
                   directional=False, keep_short=False,
                   ad_gamma=0.0, ad_ref_q=0.25, ad_clamp_lo=0.2,
                   ad_clamp_hi=5.0, ad_two_sided=False, ad_start=0)

    tc.patch_combined(cfg_off)
    patched_split = GaussianModel.densify_and_split
    # 迭代号必须 >= ad_start，否则 patch 直接回退到官方、测不出东西
    tc.STATE['iteration'] = 1000

    def run(fn):
        g = FakeGaussians(n, sc.clone())
        grads = make_grads(n, value=0.01)
        # 固定随机种子：分裂含 torch.normal 采样，不固定则无法比对
        torch.manual_seed(42)
        fn(g, grads, 0.01, extent, N)
        return g

    g_off = run(orig_split)
    g_new = run(patched_split)

    check('官方与组合版都有分裂发生（测试本身有效）',
          g_off.added is not None and g_new.added is not None,
          'off={} new={}'.format(g_off.added is not None,
                                 g_new.added is not None))

    if g_off.added and g_new.added:
        check('新增高斯数量一致（选点逻辑等价）',
              g_off.added['n'] == g_new.added['n'],
              '官方 {} vs 组合 {}'.format(g_off.added['n'],
                                          g_new.added['n']))
        check('新增高斯位置一致（采样 std 等价，即 directional 已关闭）',
              bool(torch.allclose(g_off._xyz, g_new._xyz, atol=1e-6)),
              'max diff {:.3e}'.format(
                  float((g_off._xyz - g_new._xyz).abs().max())))
        check('新增高斯尺度一致（keep_short 已关闭 -> 三轴同除 0.8N）',
              bool(torch.allclose(g_off.added['scaling'],
                                  g_new.added['scaling'], atol=1e-6)),
              'max diff {:.3e}'.format(float(
                  (g_off.added['scaling']
                   - g_new.added['scaling']).abs().max())))
        check('剪枝数量一致',
              g_off.pruned == g_new.pruned,
              '{} vs {}'.format(g_off.pruned, g_new.pruned))

    # 反向验证：开启细长感知后，结果必须**不同于**官方，
    # 否则说明开关没接上线（方法会静默失效）
    cfg_on = dict(cfg_off, directional=True, keep_short=True,
                  thin_grad_scale=0.3, ad_gamma=0.5)
    tc.patch_combined(cfg_on)
    g_thin = run(GaussianModel.densify_and_split)
    check('开启方法后尺度分布发生变化（开关确实生效）',
          g_thin.added is not None and
          not torch.allclose(g_off.added['scaling'],
                             g_thin.added['scaling'], atol=1e-6),
          '若此项 FAIL，说明 cfg 开关未接入实现，ours 组会等于 base 组')
    check('开启方法后分裂数量增加（降阈值生效）',
          g_thin.added is not None and
          g_thin.added['n'] >= g_off.added['n'],
          '官方 {} vs ours {}'.format(g_off.added['n'],
                                      g_thin.added['n'] if g_thin.added
                                      else -1))

    # 还原类方法，避免污染后续测试
    GaussianModel.densify_and_split = orig_split


# ---------------------------------------------------------------- 测试 2

def test_thin_behavior():
    """细长高斯被正确识别，且定向分裂后短轴不缩小"""
    print('\n[2] 细长结构识别与定向分裂行为')
    from thin_gs import thin_axis_stats, directional_std, split_scaling

    # 构造三类高斯：杆状(细长)、片状(两长一短)、球状
    rod = torch.tensor([[0.02, 0.02, 0.40]], device=DEV)    # 长/中 = 20
    slab = torch.tensor([[0.40, 0.35, 0.02]], device=DEV)   # 长/中 = 1.14
    ball = torch.tensor([[0.10, 0.10, 0.10]], device=DEV)   # 长/中 = 1.0
    sc = torch.cat([rod, slab, ball], dim=0)

    long_idx, ratio = thin_axis_stats(sc)
    thin = ratio > 3.0

    check('杆状高斯被判为细长', bool(thin[0]),
          'ratio={:.2f}'.format(float(ratio[0])))
    check('片状高斯未被误判为细长（s_max/s_mid 的关键作用）',
          not bool(thin[1]), 'ratio={:.2f}'.format(float(ratio[1])))
    check('球状高斯未被误判为细长', not bool(thin[2]),
          'ratio={:.2f}'.format(float(ratio[2])))
    check('杆状长轴索引正确（应为第 2 轴）', int(long_idx[0]) == 2,
          'got {}'.format(int(long_idx[0])))

    # 定向分裂：短轴 std 必须为 0
    std = directional_std(sc, long_idx, thin)
    check('细长高斯短轴 std 置零（子高斯沿杆排开）',
          float(std[0, 0]) == 0.0 and float(std[0, 1]) == 0.0,
          'std={}'.format(std[0].tolist()))
    check('细长高斯长轴 std 保留',
          abs(float(std[0, 2]) - 0.40) < 1e-6)
    check('非细长高斯 std 不受影响',
          bool(torch.allclose(std[1:], sc[1:], atol=1e-7)))

    # 尺度保留：细长高斯只缩长轴
    N = 2
    new_s = split_scaling(sc, long_idx, thin, N)
    check('细长高斯长轴被缩小',
          abs(float(new_s[0, 2]) - 0.40 / (0.8 * N)) < 1e-6,
          'got {:.4f}'.format(float(new_s[0, 2])))
    check('细长高斯短轴尺度完全保留（这是防退化的关键）',
          abs(float(new_s[0, 0]) - 0.02) < 1e-7 and
          abs(float(new_s[0, 1]) - 0.02) < 1e-7,
          'got {}'.format(new_s[0].tolist()))
    check('非细长高斯三轴同除 0.8N（官方行为）',
          bool(torch.allclose(new_s[1:], sc[1:] / (0.8 * N), atol=1e-7)))

    # 对比：若用官方方式，短轴会退化成什么
    official = sc / (0.8 * N)
    shrink = float(official[0, 0]) / float(sc[0, 0])
    check('官方方式会让短轴同步缩小（退化路径已被复现）',
          shrink < 1.0, 'short-axis ratio {:.3f}'.format(shrink))


# ---------------------------------------------------------------- 测试 3

def test_adaptive_threshold():
    """逐高斯阈值：细高斯降低、粗高斯不升高（only_lower 保证）"""
    print('\n[3] 逐高斯自适应阈值单调性与安全性')
    import adaptive_density as ad

    torch.manual_seed(1)
    n = 500
    # 尺度跨几个数量级，模拟真实场景
    s = torch.logspace(-3, -1, n, device=DEV).unsqueeze(1).repeat(1, 3)
    s = s * (0.8 + 0.4 * torch.rand((n, 3), device=DEV))
    max_grad = 0.0002

    thr = ad.per_gaussian_threshold(s, max_grad, gamma=0.5, ref_q=0.25,
                                    clamp=(0.2, 5.0),
                                    only_lower=True).squeeze(1)

    check('返回形状为 (N,)，可与 padded_grad 广播比较',
          tuple(thr.shape) == (n,), 'got {}'.format(tuple(thr.shape)))
    check('only_lower 保证阈值不超过官方值（纯增量修改）',
          float(thr.max()) <= max_grad + 1e-12,
          'max {:.6f} vs 官方 {:.6f}'.format(float(thr.max()), max_grad))
    check('clamp 下限生效，最细高斯阈值不会归零（防无限分裂爆显存）',
          float(thr.min()) >= max_grad * 0.2 - 1e-12,
          'min {:.8f}'.format(float(thr.min())))

    smin = s.min(dim=1).values
    order_s = torch.argsort(smin)
    order_t = torch.argsort(thr)
    # 细高斯（smin 小）应得到更低阈值 -> 两个排序高度一致
    top = n // 4
    overlap = len(set(order_s[:top].tolist()) &
                  set(order_t[:top].tolist())) / top
    check('最细的 25% 高斯拿到最低阈值（单调性）',
          overlap > 0.9, 'overlap {:.2f}'.format(overlap))

    # gamma=0 必须完全退化为官方标量
    thr0 = ad.per_gaussian_threshold(s, max_grad, gamma=0.0, ref_q=0.25,
                                     clamp=(0.2, 5.0),
                                     only_lower=True).squeeze(1)
    check('gamma=0 退化为官方统一阈值（消融基准可用）',
          bool(torch.allclose(thr0, torch.full_like(thr0, max_grad),
                              atol=1e-9)),
          'unique={}'.format(torch.unique(thr0).tolist()[:3]))


# ---------------------------------------------------------------- 测试 4

def test_patch_protocol():
    """eval_masked 的 patch 协议：三区域采样数一致、指标可算"""
    print('\n[4] 掩膜 patch 评测协议')
    import eval_masked as em

    H, W = 256, 256
    rng = np.random.default_rng(0)

    # 造一个散落的细长掩膜（模拟辐条/栏杆在整图分散的情形）
    mask = np.zeros((H, W), dtype=bool)
    for _ in range(12):
        y, x = rng.integers(20, H - 20), rng.integers(20, W - 20)
        length = rng.integers(30, 80)
        mask[max(0, y - 1):y + 1, x:x + length] = True
    m_in = torch.from_numpy(mask).to(DEV)

    P = em.pick_patch((H, W), 128)
    check('patch 尺寸自动收敛到不超过图像 1/3',
          P is not None and P <= min(H, W) // 3,
          'P={} for {}x{}'.format(P, H, W))
    check('小图不会被强行裁出过大 patch',
          em.pick_patch((30, 30), 128) is None or
          em.pick_patch((30, 30), 128) <= 16,
          'got {}'.format(em.pick_patch((30, 30), 128)))

    c_in = em.sample_centers(mask, 32, P, rng)
    c_out = em.sample_centers(~mask, 32, P, rng)
    check('掩膜内采样到 patch', c_in is not None and len(c_in) > 0)
    check('掩膜外采样到 patch', c_out is not None and len(c_out) > 0)
    check('两区域 patch 数一致（协议可比的前提）',
          len(c_in) == len(c_out),
          '{} vs {}'.format(len(c_in), len(c_out)))

    # 所有 patch 必须完整落在图像内
    ys, xs = c_in[:, 0], c_in[:, 1]
    check('patch 完整落在图像内（无越界）',
          bool((ys >= 0).all() and (ys + P <= H).all() and
               (xs >= 0).all() and (xs + P <= W).all()))

    # 掩膜内 patch 确实覆盖了细长结构
    cover = float(mask[ys[:, None] + np.arange(P)[None, :],
                       xs[:, None] + np.arange(P)[None, :]].mean())
    check('掩膜内 patch 平均覆盖率 > 0（patch 真的落在结构上）',
          cover > 0, 'cover={:.4f}'.format(cover))

    # 指标计算：相同图 -> PSNR=inf/SSIM=1/LPIPS≈0；不同图 -> 有区分度
    pred = torch.rand((3, H, W), device=DEV)
    gt = pred.clone()
    pm_same = em.patch_metrics(pred, gt, c_in, P)
    check('完全相同的图 PSNR 为 inf',
          pm_same['psnr'] == float('inf'), str(pm_same['psnr']))
    check('完全相同的图 SSIM ≈ 1',
          abs(pm_same['ssim'] - 1.0) < 1e-4, str(pm_same['ssim']))
    check('完全相同的图 LPIPS ≈ 0',
          pm_same['lpips'] < 1e-3, str(pm_same['lpips']))

    gt2 = (gt + 0.08 * torch.randn_like(gt)).clamp(0, 1)
    pm_diff = em.patch_metrics(pred, gt2, c_in, P)
    check('加噪后三指标同向变差',
          pm_diff['psnr'] < pm_same['psnr'] and
          pm_diff['ssim'] < pm_same['ssim'] and
          pm_diff['lpips'] > pm_same['lpips'],
          'psnr {:.3f} ssim {:.4f} lpips {:.4f}'.format(
              pm_diff['psnr'], pm_diff['ssim'], pm_diff['lpips']))

    # 空掩膜不应崩
    c_empty = em.sample_centers(np.zeros((H, W), dtype=bool), 32, P, rng)
    check('空掩膜返回 None 而不是崩溃', c_empty is None)
    pm_empty = em.patch_metrics(pred, gt, None, P)
    check('空 patch 返回 nan 而不是崩溃', np.isnan(pm_empty['psnr']))


# ---------------------------------------------------------------- 测试 5

def test_argparse():
    """命令行参数 -> cfg 开关映射正确（消融组合不出错）"""
    print('\n[5] 命令行参数解析与消融映射')
    import thin_combined as tc

    def parse(argv):
        old = sys.argv
        sys.argv = ['train_combined.py'] + argv
        try:
            return tc.parse_combined_args()
        finally:
            sys.argv = old

    cfg, rest = parse(['-s', 'data/x', '-m', 'output/y', '--ours_thin',
                       '--eval', '-r', '2'])
    check('默认启用全部四项改动（A3 完整方法）',
          cfg['ad_gamma'] > 0 and cfg['thin_grad_scale'] < 1.0 and
          cfg['directional'] and cfg['keep_short'], str(cfg))
    check('官方参数被完整保留在 remaining 里',
          '-s' in rest and '-m' in rest and '--eval' in rest and
          '-r' in rest, str(rest))
    check('本方法私有参数已从 remaining 摘除',
          '--ours_thin' not in rest and '--ad_gamma' not in rest)
    check('ad_start 默认为 0（3DGS 从 500 步才致密化，不能设太大）',
          cfg['ad_start'] == 0, str(cfg['ad_start']))

    cfg, _ = parse(['--ours_thin', '--ad_gamma', '0'])
    check('A2 消融：只保留细长感知',
          cfg['ad_gamma'] == 0 and cfg['directional'] and cfg['keep_short'])

    cfg, _ = parse(['--ours_thin', '--thin_grad_scale', '1.0',
                    '--no_directional', '--no_keep_short'])
    check('A1 消融：只保留逐高斯阈值',
          cfg['thin_grad_scale'] == 1.0 and not cfg['directional']
          and not cfg['keep_short'] and cfg['ad_gamma'] > 0)

    cfg, _ = parse(['--eval', '-r', '2'])
    check('不传 --ours_thin 时为 base 模式（不装任何 patch）',
          not cfg['ours_thin'])

    cfg, _ = parse(['--ours_thin', '--ad_gamma', '0',
                    '--thin_grad_scale', '1.0', '--no_directional',
                    '--no_keep_short'])
    check('四项全关可被识别为官方等价（用于校验 base 一致性）',
          cfg['ad_gamma'] == 0 and cfg['thin_grad_scale'] == 1.0 and
          not cfg['directional'] and not cfg['keep_short'])


# ---------------------------------------------------------------- 测试 6

def test_imports():
    """导入链完整性：远程环境缺依赖时能立刻定位

    本机通常没编译 simple_knn / diff_gaussian_rasterization 这两个 CUDA
    扩展（它们只在远程训练机上装）。缺扩展导致 scene / gaussian_renderer
    导入失败属于**环境限制**，不是代码问题 —— 因此先按真实环境试一次，
    失败后注入桩模块重试，并把结论分开报告，避免把环境问题误判成 FAIL。
    """
    print('\n[6] 导入链与依赖')

    cuda_ext_mods = ['scene', 'gaussian_renderer']
    plain_mods = ['torch', 'numpy', 'cv2',
                  'utils.general_utils', 'utils.loss_utils', 'arguments',
                  'thin_gs', 'thin_split', 'thin_struct',
                  'adaptive_density', 'thin_combined', 'eval_masked']

    for m in plain_mods:
        try:
            __import__(m)
            check('import {}'.format(m), True)
        except Exception as e:
            check('import {}'.format(m), False,
                  '{}: {}'.format(type(e).__name__, e))

    # 依赖 CUDA 扩展的模块：先真实导入，失败则注入桩后重试
    ext_missing = []
    for m in cuda_ext_mods:
        try:
            __import__(m)
            check('import {}（真实 CUDA 扩展）'.format(m), True)
        except ModuleNotFoundError as e:
            ext_missing.append((m, str(e)))
        except Exception as e:
            check('import {}'.format(m), False,
                  '{}: {}'.format(type(e).__name__, e))

    if ext_missing:
        names = ', '.join('{} ({})'.format(m, err)
                          for m, err in ext_missing)
        print('  [环境] 本机缺少 CUDA 扩展: {}'.format(names))
        print('         这属于环境差异，远程训练机已编译安装；'
              '下面注入桩模块验证导入链本身无环、无语法错误。')
        _stub_cuda_exts()
        for m, _ in ext_missing:
            for k in list(sys.modules):
                if k == m or k.startswith(m + '.'):
                    del sys.modules[k]
            try:
                __import__(m)
                check('import {}（桩模块，验证导入链无环）'.format(m), True)
            except Exception as e:
                check('import {}（桩模块）'.format(m), False,
                      '{}: {}'.format(type(e).__name__, e))

    try:
        from lpipsPyTorch.modules.lpips import LPIPS
        check('import lpipsPyTorch.LPIPS（类，非函数）', True)
    except Exception as e:
        check('import lpipsPyTorch.LPIPS', False, str(e))

    # LPIPS 权重需要联网下载，远程机器若无网会在这里失败
    try:
        from lpipsPyTorch.modules.utils import get_state_dict
        sd = get_state_dict('vgg', '0.1')
        check('LPIPS vgg 权重可加载（远程需能访问 torch.hub 缓存）',
              len(sd) > 0, '{} keys'.format(len(sd)))
    except Exception as e:
        check('LPIPS vgg 权重可加载', False,
              '{}: {}'.format(type(e).__name__, e))


# ---------------------------------------------------------------- 测试 7

def test_sentinel_evidence():
    """证据链回归：哨兵必须是纯 ASCII，日志必须含 installed 与 cfg 快照。

    背景（已踩过的坑）：中文 Windows 下子进程 stdout 按 GBK 写盘，父进程
    按 UTF-8 读回，`已安装` 变乱码，于是"方法明明已生效"被判为"patch 未装
    上"。更糟的是这个误报会掩盖真实失效 —— 检测手段本身不可靠时，
    ours 静默等于 base 的实验就可能被当成正常结果收进论文。

    因此校验只认两条与编码无关的证据：
      1. 纯 ASCII 哨兵 [thin_combined][INSTALLED] / [FIRST_FIRED]
      2. UTF-8 写盘的 thin_combined_log.json 里的 installed / cfg / split_log
    """
    print('\n[7] 证据链：ASCII 哨兵与 JSON 日志（防编码误报回归）')
    if DEV != 'cuda':
        print('  [SKIP] 需要 CUDA')
        return

    _stub_cuda_exts()
    import thin_combined as tc
    from scene.gaussian_model import GaussianModel

    orig_split = GaussianModel.densify_and_split
    orig_clone = GaussianModel.densify_and_clone
    orig_ulr = GaussianModel.update_learning_rate

    try:
        # --- 捕获 print 输出，检查哨兵 ---
        import io
        import contextlib

        cfg = dict(thin_ratio=3.0, thin_grad_scale=0.3,
                   directional=True, keep_short=True,
                   ad_gamma=0.5, ad_ref_q=0.25, ad_clamp_lo=0.2,
                   ad_clamp_hi=5.0, ad_two_sided=False, ad_start=0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tc.patch_combined(cfg)
            installed_out = buf.getvalue()

        check('安装时打印纯 ASCII 哨兵 [thin_combined][INSTALLED]',
              '[thin_combined][INSTALLED]' in installed_out)
        check('安装哨兵里含完整配置（便于事后核对消融组开关）',
              all(k in installed_out for k in
                  ('thin_ratio=', 'ad_gamma=', 'directional=',
                   'keep_short=')),
              installed_out.strip()[:120])
        check('STATE.installed 已置 True',
              tc.STATE.get('installed') is True)
        check('STATE.cfg 记录了生效配置快照',
              tc.STATE.get('cfg', {}).get('ad_gamma') == 0.5,
              str(tc.STATE.get('cfg')))

        # --- 触发一次分裂，检查 FIRST_FIRED 哨兵 ---
        torch.manual_seed(0)
        n = 200
        sc = torch.rand((n, 3), device=DEV) * 0.5 + 0.05
        sc[:20] = torch.tensor([0.02, 0.02, 0.40], device=DEV)
        tc.STATE['iteration'] = 600

        g = FakeGaussians(n, sc.clone())
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            torch.manual_seed(42)
            GaussianModel.densify_and_split(
                g, make_grads(n, value=0.01), 0.01, 1.0, 2)
        fired_out = buf2.getvalue()

        check('首次分裂时打印纯 ASCII 哨兵 [thin_combined][FIRST_FIRED]',
              '[thin_combined][FIRST_FIRED]' in fired_out)
        check('FIRST_FIRED 含 n_split / n_thin / thin_frac 关键数字',
              all(k in fired_out for k in
                  ('n_split=', 'n_thin=', 'thin_frac_all=')),
              fired_out.strip()[:140])
        check('split_log 已记录（JSON 日志的数据来源）',
              len(tc.STATE['split_log']) > 0)

        # --- 哨兵必须纯 ASCII：这是整个防误报设计的前提 ---
        sentinel_lines = [l for l in
                          (installed_out + fired_out).splitlines()
                          if '[INSTALLED]' in l or '[FIRST_FIRED]' in l]
        check('哨兵行确实存在', len(sentinel_lines) >= 2,
              'got {} lines'.format(len(sentinel_lines)))
        non_ascii = []
        for l in sentinel_lines:
            try:
                l.encode('ascii')
            except UnicodeEncodeError:
                non_ascii.append(l[:60])
        check('哨兵行 100% 纯 ASCII（GBK 控制台下不会乱码）',
              not non_ascii, str(non_ascii))

        # --- 模拟 GBK 乱码场景：ASCII 哨兵仍应可被识别 ---
        # 这正是当初误报的根因，这里直接把它固化成断言
        gbk_mangled = installed_out.encode('utf-8').decode(
            'gbk', errors='replace')
        check('即使中文被 GBK 解码破坏，ASCII 哨兵仍可识别',
              '[thin_combined][INSTALLED]' in gbk_mangled,
              '乱码后样本: {}'.format(gbk_mangled[:80]))
        check('对照：中文标记在 GBK 误读下确实会丢失（复现原 bug）',
              '已安装' not in gbk_mangled)

        # --- JSON 日志结构必须含校验所需字段 ---
        dump = {'installed': tc.STATE.get('installed', False),
                'cfg': tc.STATE.get('cfg', {}),
                'final_iteration': tc.STATE['iteration'],
                'n_split_events': len(tc.STATE['split_log']),
                'ad_log': tc.STATE['ad_log'],
                'split_log': tc.STATE['split_log']}
        txt = json.dumps(dump, ensure_ascii=False)
        reloaded = json.loads(txt)
        check('JSON 日志含 installed 字段',
              reloaded['installed'] is True)
        check('JSON 日志含 cfg 快照',
              reloaded['cfg'].get('thin_grad_scale') == 0.3)
        check('JSON 日志含 n_split_events',
              reloaded['n_split_events'] > 0)
        check('JSON 日志含逐次 split 的 thin_frac_all',
              'thin_frac_all' in reloaded['split_log'][-1])
        check('JSON 往返不丢中文（写盘用 UTF-8，与控制台编码无关）',
              json.loads(json.dumps({'k': '细长结构'},
                                    ensure_ascii=False))['k'] == '细长结构')
    finally:
        GaussianModel.densify_and_split = orig_split
        GaussianModel.densify_and_clone = orig_clone
        GaussianModel.update_learning_rate = orig_ulr


def test_thin_gate():
    """占比断路器：切断"降阈->更多分裂->更多细长->继续降阈"的正反馈

    背景（已实测）：不设断路器时，bicycle 上 thin_frac_all 从 iter 600 的
    3.2% 单调涨到 iter 6500 的 33.9%，高斯数比基线多 34%。当 1/3 高斯都算
    "细长"时方法退化成全局加容量，双重差分 p=0.43 不显著，立论站不住。

    本测试锁住断路器的三个关键性质：
      1. 占比未超限时不干预（不能误伤正常的细长结构）
      2. 超限时按细长比 top-k 保留，优先保护最极端的真细长结构
      3. frac_cap=0 关闭断路器，退化为不裁剪（消融对照用）
    """
    print('\n[8] 占比断路器（防细长占比失控）')
    import thin_combined as tc

    dev = DEV
    # 构造：10 个细长（ratio 4~13，各不相同）+ 90 个非细长（ratio 1.5）
    n = 100
    ratio = torch.full((n,), 1.5, device=dev)
    ratio[:10] = torch.arange(4.0, 14.0, device=dev)   # 4,5,...,13
    thin = ratio > 3.0
    check('测试构造：10 个细长 / 90 个非细长',
          int(thin.sum()) == 10, 'got {}'.format(int(thin.sum())))

    # --- 性质 1：未超限不干预 ---
    # cap=0.15 -> 允许 15 个，实际只有 10 个，不应裁剪
    g, ng = tc.thin_gate(thin, ratio, 0.15)
    check('占比未超限时完全不干预（不误伤正常细长结构）',
          ng == 10 and bool(torch.equal(g, thin)),
          'n_gate={}'.format(ng))

    # --- 性质 2：超限时按细长比 top-k 保留 ---
    # cap=0.05 -> 只允许 5 个。ratio[:10]=arange(4,14)，即下标 0 的 ratio 最低
    # (4)、下标 9 最高 (13)，所以应保留下标 {5,6,7,8,9}（ratio 9~13）。
    g5, ng5 = tc.thin_gate(thin, ratio, 0.05)
    check('超限时裁剪到 cap*N 个', ng5 == 5, 'n_gate={}'.format(ng5))
    kept = set(torch.nonzero(g5, as_tuple=True)[0].tolist())
    expect = {5, 6, 7, 8, 9}     # ratio 9,10,11,12,13 所在的下标
    check('保留的是细长比最高的 top-k（优先保护真细长结构）',
          kept == expect,
          'kept={} expect={}'.format(sorted(kept), sorted(expect)))
    check('被裁掉的是细长比较低的（ratio 4~8，下标 0~4）',
          all(i not in kept for i in range(0, 5)))
    check('裁剪只影响 gate，不改变 thin_all 形状事实',
          int(thin.sum()) == 10,
          '定向分裂仍应作用于全部 10 个细长高斯')
    check('被保留者的 ratio 均高于被裁掉者（top-k 排序正确）',
          float(ratio[torch.tensor(sorted(kept), device=dev)].min()) >
          float(ratio[torch.tensor(sorted(set(range(10)) - kept),
                                   device=dev)].max()))

    # --- 单调性：cap 越小保留越少，不能出现反弹 ---
    counts = []
    for cap in (0.20, 0.10, 0.06, 0.03, 0.01):
        _, c = tc.thin_gate(thin, ratio, cap)
        counts.append(c)
    check('cap 递减时保留数单调不增（无振荡）',
          all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1)),
          str(counts))

    # --- 性质 3：关闭断路器 ---
    g0, ng0 = tc.thin_gate(thin, ratio, 0.0)
    check('frac_cap=0 关闭断路器，退化为不裁剪（消融对照）',
          ng0 == 10 and bool(torch.equal(g0, thin)))
    gn, ngn = tc.thin_gate(thin, ratio, -1.0)
    check('frac_cap<0 同样视为关闭', ngn == 10)

    # --- 边界：无细长高斯 / 极小 N ---
    none_thin = torch.zeros(n, dtype=torch.bool, device=dev)
    _, ng_none = tc.thin_gate(none_thin, ratio, 0.15)
    check('无细长高斯时不崩溃且返回 0', ng_none == 0)

    tiny = torch.ones(3, dtype=torch.bool, device=dev)
    tiny_ratio = torch.full((3,), 5.0, device=dev)
    # cap=0.15 -> cap_n = int(0.45) = 0，此时应不裁剪（避免全裁光）
    _, ng_tiny = tc.thin_gate(tiny, tiny_ratio, 0.15)
    check('N 过小导致 cap_n=0 时不裁剪（避免误伤全部）',
          ng_tiny == 3, 'n_gate={}'.format(ng_tiny))

    # --- 参数解析与配置贯通 ---
    def parse(argv):
        old = sys.argv
        sys.argv = ['train_combined.py'] + argv
        try:
            return tc.parse_combined_args()
        finally:
            sys.argv = old

    cfg, _ = parse(['--ours_thin'])
    check('默认启用断路器，上限 0.15',
          cfg.get('thin_frac_cap') == 0.15, str(cfg.get('thin_frac_cap')))
    cfg2, _ = parse(['--ours_thin', '--thin_frac_cap', '0'])
    check('可显式关闭断路器（消融对照）',
          cfg2.get('thin_frac_cap') == 0.0)
    cfg3, _ = parse(['--ours_thin', '--thin_frac_cap', '0.08'])
    check('上限可调节', cfg3.get('thin_frac_cap') == 0.08)


def _help_literals_from_ast(tree):
    """用 ast 抽取所有 add_argument(...) 调用里 help= 的字符串字面量。

    为什么必须用 ast 而不是正则：help 常写成跨多行的相邻字符串拼接
    （`help='第一行'\n     '第二行 %%'`）。正则会漏掉这种形态里的裸 %
    —— 实测过：正则版对多行拼接里的裸 % 检测不到，是假绿。
    ast 能正确还原拼接结果，且能定位行号。

    返回 [(行号, help字符串)]，非字面量（如 help=f(x)）跳过。
    """
    import ast
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        fname = fn.attr if isinstance(fn, ast.Attribute) else \
            (fn.id if isinstance(fn, ast.Name) else None)
        if fname != 'add_argument':
            continue
        for kw in node.keywords:
            if kw.arg != 'help':
                continue
            try:
                val = ast.literal_eval(kw.value)
            except Exception:
                continue          # 动态 help，无法静态判定，跳过
            if isinstance(val, str):
                out.append((getattr(node, 'lineno', 0), val))
    return out


def test_argparse_help_percent():
    """守卫：所有脚本的 argparse help 里不能有未转义的裸 %

    argparse 会对 help 做 `help % params` 格式化，help 里出现单个 `%`
    （如 "3%"、"34%"）就抛 ValueError: unsupported format character，脚本
    连 --help 都跑不起来。这个坑踩过两次（eval_masked 的 patch help、
    thin_combined 的 thin_frac_cap help），且都是**多行拼接**形态 ——
    所以必须用 ast 扫描，正则会漏检多行拼接（已验证是假绿）。
    """
    print('\n[9] 守卫：argparse help 里的裸百分号（ast 扫描，已踩坑两次）')

    scripts = ['thin_combined.py', 'train_combined.py', 'eval_masked.py',
               'batch_masks.py', 'run_experiments.py', 'collect_results.py',
               'run_smoke.py', 'analyze_pair.py', 'diagnose.py']
    src_dir = os.path.dirname(os.path.abspath(__file__))

    import ast
    bad = []
    scanned = 0
    for name in scripts:
        p = os.path.join(src_dir, name)
        if not os.path.exists(p):
            continue
        try:
            tree = ast.parse(open(p, encoding='utf-8').read())
        except SyntaxError as e:
            bad.append('{}: 语法错误 {}'.format(name, e))
            continue
        for lineno, help_val in _help_literals_from_ast(tree):
            scanned += 1
            try:
                help_val % {}        # 复刻 argparse 的格式化动作
            except (ValueError, TypeError) as e:
                bad.append('{}:{} 裸% -> "{}..." ({})'.format(
                    name, lineno, help_val[:40], type(e).__name__))

    check('扫描到 add_argument 的 help 字面量（守卫确实在工作）',
          scanned > 0, 'scanned={}'.format(scanned))
    check('所有脚本的 argparse help 无裸 %（多行拼接也能检出）',
          not bad,
          '\n      ' + '\n      '.join(bad) if bad else '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=int, default=None,
                    help='只跑指定编号的测试（1-9）')
    ap.add_argument('--no-lpips', action='store_true',
                    help='跳过 LPIPS 权重下载测试（离线机器用）')
    args = ap.parse_args()

    print('=' * 60)
    print('本地自检（device={}）'.format(DEV))
    print('=' * 60)

    tests = {1: test_equivalence, 2: test_thin_behavior,
             3: test_adaptive_threshold, 4: test_patch_protocol,
             5: test_argparse, 6: test_imports,
             7: test_sentinel_evidence, 8: test_thin_gate,
             9: test_argparse_help_percent}
    for k in sorted(tests):
        if args.only and args.only != k:
            continue
        if args.no_lpips and k == 6:
            print('\n[6] 已跳过（--no-lpips）')
            continue
        tests[k]()

    print('\n' + '=' * 60)
    print('通过 {} 项，失败 {} 项'.format(len(_PASS), len(_FAIL)))
    if _FAIL:
        print('\n失败明细：')
        for name, detail in _FAIL:
            print('  - {} {}'.format(name, detail))
        print('\n不要上远程机器跑训练，先修掉这些。')
        return 1
    print('\n全部通过，可以上远程机器跑 smoke test。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
