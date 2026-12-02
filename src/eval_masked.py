# -*- coding: utf-8 -*-
"""掩膜内外分区评测：量化 3DGS 在细长结构上的短板

方向一的立论前提是"3DGS 在细长结构上明显更差"。这个前提必须先在公开
数据上量出来，否则整个方向没有落脚点。

## 指标口径（与 3DGS 官方 metrics.py 完全一致）

全部复用官方实现，保证与已发表表格可直接对比：
  PSNR  -> utils.image_utils.psnr 的同款公式
  SSIM  -> utils.loss_utils.ssim (window_size=11)
  LPIPS -> lpipsPyTorch LPIPS('vgg')，输入 [0,1]、形状 (B,3,H,W)

注意 lpipsPyTorch.lpips 是**函数**（每次调用都新建网络并重新下载权重），
本模块直接缓存 LPIPS 类实例，避免逐视角重复初始化。

## 局部区域怎么量（关键设计）

细长结构（辐条、栏杆、电线）在整幅图中是**散落**的，若用最小包围盒裁剪，
包围盒常常接近整张图，"掩膜内 SSIM"会退化成约等于整图 SSIM，掩膜内外的
区分度直接消失 —— 而区分度正是本方向的立论基础。

因此局部指标改用**固定尺寸 patch 协议**：
  1. 在掩膜内随机取 K 个像素作中心，裁出 K 个 P×P 的 patch -> "掩膜内"
  2. 在对照掩膜内同样取 K 个中心，裁 K 个 patch            -> "对照区"
  3. 在掩膜外取 K 个中心，裁 K 个 patch                      -> "掩膜外"
三个区域用**完全相同**的 patch 尺寸与数量，度量协议一致才可比。
PSNR/SSIM/LPIPS 三项都在同一批 patch 上算，避免不同指标口径打架。

整图指标（*_all）不做裁剪，用于对标官方协议下的常规表格。

## 对照区为什么必要

掩膜内指标偏低可能仅仅因为它落在高频区域（树叶、草地也是高频），与"细长
结构"这一属性无关。control_mask 按梯度强度分层匹配采样，构造一个同样高频、
但不含细长结构的区域。gap_vs_ctrl 才是能写进论文的有效证据。
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
import cv2

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, 'gaussian-splatting'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 官方指标实现（与 metrics.py 同口径）
from utils.loss_utils import ssim as _gs_ssim

# LPIPS 网络缓存：lpipsPyTorch.lpips() 是函数，每次调用都会新建 LPIPS
# 实例并重新走 torch.hub 下载权重，逐视角调用会慢到不可用。
_LPIPS_CRIT = None


def _get_lpips():
    global _LPIPS_CRIT
    if _LPIPS_CRIT is None:
        from lpipsPyTorch.modules.lpips import LPIPS
        _LPIPS_CRIT = LPIPS('vgg', '0.1').cuda().eval()
        for p in _LPIPS_CRIT.parameters():
            p.requires_grad = False
    return _LPIPS_CRIT


# ---------------------------------------------------------------- 基础指标

def masked_psnr(pred, gt, mask):
    """掩膜加权 PSNR（逐像素精确加权，不裁剪）

    Args:
        pred, gt: (3,H,W) float tensor in [0,1]
        mask: (H,W) bool tensor
    """
    if mask.sum() == 0:
        return float('nan')
    m = mask.unsqueeze(0).expand_as(pred)
    mse = ((pred - gt) ** 2)[m].mean().item()
    if mse <= 0:
        return float('inf')
    return float(-10.0 * np.log10(mse))


def full_ssim(pred, gt):
    """整图 SSIM，直接调用官方实现"""
    return float(_gs_ssim(pred.unsqueeze(0), gt.unsqueeze(0)).item())


def full_lpips(pred, gt):
    """整图 LPIPS。输入 [0,1]、形状 (1,3,H,W)，与官方 metrics.py 一致"""
    with torch.no_grad():
        d = _get_lpips()(pred.unsqueeze(0), gt.unsqueeze(0))
    return float(d.mean().item())


# ---------------------------------------------------------------- patch 协议

def pick_patch(roi_hw, patch, min_side=16):
    """把 patch 尺寸收敛到不超过图像 1/3，且不低于 min_side"""
    h, w = roi_hw
    p = int(min(patch, max(min_side, min(h, w) // 3)))
    if p < min_side:
        return None
    return p


def sample_centers(mask_hw, n, patch, rng):
    """在 mask 内随机取 n 个 patch 左上角坐标，返回 (n,2) [y0,x0]

    patch 必须完整落在图像内，所以中心点会被 clamp 到边界。
    mask 内像素不足 n 个时有放回采样。
    """
    h, w = mask_hw.shape
    if h < patch or w < patch:
        return None
    ys, xs = np.nonzero(mask_hw)
    if ys.size == 0:
        return None
    idx = rng.integers(0, ys.size, size=n)
    cy, cx = ys[idx], xs[idx]
    y0 = np.clip(cy - patch // 2, 0, h - patch)
    x0 = np.clip(cx - patch // 2, 0, w - patch)
    return np.stack([y0, x0], axis=1)


def gather_patches(img_chw, centers, patch):
    """按左上角坐标批量裁 patch，返回 (n,3,P,P) GPU tensor"""
    out = torch.empty((centers.shape[0], 3, patch, patch),
                      device=img_chw.device, dtype=img_chw.dtype)
    for i, (y0, x0) in enumerate(centers):
        out[i] = img_chw[:, y0:y0 + patch, x0:x0 + patch]
    return out


def patch_metrics(pred, gt, centers, patch):
    """在同一批 patch 上算 PSNR/SSIM/LPIPS

    三个指标共用同一组 centers，保证"掩膜内 vs 对照区"的差异只来自
    区域本身，不来自度量方式。
    """
    if centers is None or centers.shape[0] == 0:
        return {'psnr': float('nan'), 'ssim': float('nan'),
                'lpips': float('nan'), 'n_patch': 0}
    p = gather_patches(pred, centers, patch)
    g = gather_patches(gt, centers, patch)

    mse = ((p - g) ** 2).mean().item()
    psnr = float('inf') if mse <= 0 else float(-10.0 * np.log10(mse))

    ssim = float(_gs_ssim(p, g).item())
    with torch.no_grad():
        d = _get_lpips()(p, g)
    # 该库返回 (1,1,1,1)，但对 batch 维是【求和】而非求均值。
    # 实测：同一内容 batch=1 得 0.0448，batch=64 得 2.8655 = 64x0.0448。
    # 不除回去，局部 LPIPS 会被放大 n_patch 倍 —— 表里 4.11 其实是 0.064。
    # 整图路径 batch=1，两者一致，故 full_lpips 不受影响。
    lpips = float(d.sum().item() / p.shape[0])

    return {'psnr': psnr, 'ssim': ssim, 'lpips': lpips,
            'n_patch': int(centers.shape[0])}


# ---------------------------------------------------------------- 掩膜处理

def load_mask_for(img_name, mask_dir, hw):
    """读取掩膜并对齐到渲染分辨率"""
    p = os.path.join(mask_dir, os.path.splitext(img_name)[0] + '.png')
    if not os.path.exists(p):
        return None
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    h, w = hw
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(m > 127)


def dilate_mask_t(mask_t, iters=2):
    """膨胀掩膜，用于生成"结构邻域"区域"""
    m = mask_t.numpy().astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return torch.from_numpy(cv2.dilate(m, k, iterations=iters) > 0)


def control_mask(gt_bgr, thin_m, n_target=None):
    """构造对照掩膜：与细长结构掩膜"边缘强度相当"的普通高频区域

    1. 计算梯度幅值，只在细长掩膜**之外**取候选
    2. 按细长掩膜内的梯度强度分布做分层匹配采样
    3. 采到与细长掩膜相同的像素数
    """
    gray = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)
    mag = np.sqrt(gx * gx + gy * gy)

    thin = thin_m > 0
    if thin.sum() == 0:
        return np.zeros_like(thin)
    ref = mag[thin]
    edges = np.percentile(ref, [0, 20, 40, 60, 80, 100])
    out = np.zeros_like(thin)
    rng = np.random.default_rng(0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        need = int(((ref >= lo) & (ref < hi)).sum())
        if need == 0:
            continue
        cand = np.flatnonzero((~thin).ravel() &
                              (mag.ravel() >= lo) & (mag.ravel() < hi))
        if len(cand) == 0:
            continue
        pick = rng.choice(cand, size=min(need, len(cand)), replace=False)
        out.ravel()[pick] = True
    return out


# ---------------------------------------------------------------- 场景加载

def build_scene(model_path, source_path, images_sub, iteration=-1,
                resolution=-1):
    """加载已训练模型与测试相机

    不用 render.py 的 render_set：它把输出存成 00000.png 序号，丢失原始
    文件名，无法与按文件名组织的掩膜对应。
    """
    from scene import Scene
    from gaussian_renderer import GaussianModel
    from arguments import ModelParams, PipelineParams
    from argparse import ArgumentParser

    # 不用 sentinel=True：那会把未显式传入的参数留成 None，
    # 导致 load_ply 里 sh_degree 参与算术时报 TypeError
    parser = ArgumentParser()
    mp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([])
    args.model_path = model_path
    args.source_path = os.path.abspath(source_path)
    args.images = images_sub
    args.eval = True
    # 必须与训练时的 -r 一致。3DGS 是连续表示，渲染分辨率可以与训练不同，
    # 但那样测出的 PSNR 不再是官方协议下的值：模型没在该尺度上被监督过，
    # 细长结构恰恰是超分辨渲染时最先崩的部分，会把净差距虚高。
    args.resolution = resolution
    args.data_device = 'cuda'
    args.white_background = False
    args.train_test_exp = False
    args.depths = ''          # 不使用深度监督，避免查找 depth_params.json
    dataset = mp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    return scene, gaussians, pipe, dataset


# ---------------------------------------------------------------- 主评测

def evaluate(model_path, source_path, mask_dir, images_sub='images',
             iteration=-1, split='test', save_vis=None, max_views=None,
             resolution=-1, patch=128, n_patch=64, seed=0):
    """在掩膜内/外/对照区分区评测，返回逐视角与汇总结果

    Args:
        patch:   局部指标的 patch 边长（像素），会自动收敛到不超过图像 1/3
        n_patch: 每个区域每个视角采样的 patch 数
    """
    from gaussian_renderer import render

    scene, gaussians, pipe, dataset = build_scene(
        model_path, source_path, images_sub, iteration, resolution)
    bg = torch.tensor([0., 0., 0.], dtype=torch.float32, device='cuda')
    views = (scene.getTestCameras() if split == 'test'
             else scene.getTrainCameras())
    if max_views:
        views = views[:max_views]

    rows = []
    used_patch = None
    with torch.no_grad():
        for i, view in enumerate(views):
            out = render(view, gaussians, pipe, bg,
                         use_trained_exp=False, separate_sh=False)
            pred = out['render'].clamp(0, 1)
            gt = view.original_image[:3].clamp(0, 1).cuda()
            H, W = gt.shape[1], gt.shape[2]

            m = load_mask_for(view.image_name, mask_dir, (H, W))
            if m is None or m.sum() == 0:
                continue
            m_in = m.cuda()
            m_out = ~m_in

            # 强度匹配的对照区域，排除"高频区域天生指标低"
            gt_bgr = (gt.permute(1, 2, 0).cpu().numpy()[:, :, ::-1]
                      * 255).astype(np.uint8)
            m_ctrl_np = control_mask(gt_bgr, m.numpy(), None)
            m_ctrl = torch.from_numpy(m_ctrl_np).cuda()

            # patch 尺寸按当前视角分辨率收敛，全程保持一致
            if used_patch is None:
                used_patch = pick_patch((H, W), patch)
                if used_patch is None:
                    raise RuntimeError(
                        '图像 {}x{} 太小，无法做 patch 评测'.format(H, W))
            P = used_patch
            rng = np.random.default_rng(seed + i)
            c_in = sample_centers(m_in.cpu().numpy(), n_patch, P, rng)
            c_ctrl = sample_centers(m_ctrl_np, n_patch, P, rng)
            c_out = sample_centers(m_out.cpu().numpy(), n_patch, P, rng)

            pm_in = patch_metrics(pred, gt, c_in, P)
            pm_ctrl = patch_metrics(pred, gt, c_ctrl, P)
            pm_out = patch_metrics(pred, gt, c_out, P)

            rows.append({
                'name': view.image_name,
                # --- 整图（对标官方协议）---
                'psnr_all': masked_psnr(pred, gt, torch.ones_like(m_in)),
                'ssim_all': full_ssim(pred, gt),
                'lpips_all': full_lpips(pred, gt),
                # --- 掩膜加权 PSNR（逐像素精确，不裁剪）---
                'psnr_in_w': masked_psnr(pred, gt, m_in),
                'psnr_out_w': masked_psnr(pred, gt, m_out),
                'psnr_ctrl_w': masked_psnr(pred, gt, m_ctrl),
                # --- patch 协议下的分区指标 ---
                'psnr_in': pm_in['psnr'],
                'ssim_in': pm_in['ssim'],
                'lpips_in': pm_in['lpips'],
                'psnr_ctrl': pm_ctrl['psnr'],
                'ssim_ctrl': pm_ctrl['ssim'],
                'lpips_ctrl': pm_ctrl['lpips'],
                'psnr_out': pm_out['psnr'],
                'ssim_out': pm_out['ssim'],
                'lpips_out': pm_out['lpips'],
                # --- 元信息 ---
                'mask_ratio': float(m_in.float().mean().item()),
                'ctrl_ratio': float(m_ctrl.float().mean().item()),
                'n_patch_in': pm_in['n_patch'],
                'n_patch_ctrl': pm_ctrl['n_patch'],
                'patch_size': P,
                # 实际渲染分辨率，用于确认与训练分辨率是否一致
                'render_hw': (int(H), int(W)),
            })

            if save_vis and i < 3:
                _save_vis(pred, gt, m_in, save_vis, view.image_name)

    if not rows:
        raise RuntimeError('没有匹配到任何掩膜，检查 mask_dir: {}'.format(
            mask_dir))

    _keys = ('psnr_all', 'ssim_all', 'lpips_all',
             'psnr_in_w', 'psnr_out_w', 'psnr_ctrl_w',
             'psnr_in', 'ssim_in', 'lpips_in',
             'psnr_ctrl', 'ssim_ctrl', 'lpips_ctrl',
             'psnr_out', 'ssim_out', 'lpips_out',
             'mask_ratio', 'ctrl_ratio')
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in _keys}

    # 净差距：相对"同等边缘强度的非细长区域"的劣势，这是论文的核心证据
    agg['gap_psnr'] = agg['psnr_ctrl'] - agg['psnr_in']
    agg['gap_ssim'] = agg['ssim_ctrl'] - agg['ssim_in']
    agg['gap_lpips'] = agg['lpips_in'] - agg['lpips_ctrl']
    # 含高频平凡因素的粗差距（外 - 内）
    agg['gap_psnr_out'] = agg['psnr_out'] - agg['psnr_in']
    agg['gap_ssim_out'] = agg['ssim_out'] - agg['ssim_in']
    agg['gap_lpips_out'] = agg['lpips_in'] - agg['lpips_out']
    agg['n_views'] = len(rows)
    agg['patch_size'] = used_patch
    return rows, agg


def _save_vis(pred, gt, mask, out_dir, name):
    """存渲染/GT/误差图，便于目视确认差距的来源"""
    os.makedirs(out_dir, exist_ok=True)
    p = (pred.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    g = (gt.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    err = np.abs(p.astype(np.int16) - g.astype(np.int16)).mean(2)
    err = np.clip(err * 4, 0, 255).astype(np.uint8)
    err = cv2.applyColorMap(err, cv2.COLORMAP_INFERNO)
    mk = mask.cpu().numpy()
    ov = g.copy()[:, :, ::-1].copy()
    ov[mk] = (0.3 * ov[mk] + 0.7 * np.array([0, 0, 255])).astype(np.uint8)
    row = np.hstack([g[:, :, ::-1], p[:, :, ::-1], err, ov])
    cv2.imwrite(os.path.join(out_dir, '{}_vis.png'.format(name)), row)


def _print_block(title, agg, k_all, k_in, k_ctrl, k_out,
                 g_ctrl, g_out, unit='', better_high=True):
    print('── {}{} ──'.format(title, unit))
    print('{:<16}{:>10.4f}'.format('整图', agg[k_all]))
    print('{:<16}{:>10.4f}   <- 细长结构'.format('掩膜内', agg[k_in]))
    print('{:<16}{:>10.4f}'.format('对照区', agg[k_ctrl]))
    print('{:<16}{:>10.4f}'.format('掩膜外', agg[k_out]))
    note = '正值=细长结构更差' if better_high else '正值=细长结构更差'
    print('{:<16}{:>10.4f}   <- 净差距（对照-内），{}'.format(
        '差距 (对照-内)', agg[g_ctrl], note))
    print('{:<16}{:>10.4f}   (含高频平凡因素)'.format(
        '差距 (外-内)', agg[g_out]))
    print()


def read_train_cfg(model_path):
    """从模型目录的 cfg_args 读取训练时的 images / resolution。

    为什么必须自动读：官方 render.py 通过 get_combined_args 从 cfg_args
    取训练配置，因此它渲染的分辨率必然与训练一致。而本脚本此前要求人工
    传 -i / -r，一旦漏传就会在错误分辨率上渲染 —— 实测训练用
    images_4 + r2，评测却跑在全分辨率，PSNR 从 27.29 掉到 21.30，
    整整 6 dB 的假象，而且不报错。这类错误靠人记参数防不住，只能让脚本
    自己去读。

    cfg_args 格式是 `Namespace(images='images_4', resolution=2, ...)`，
    不是 dict 字面量，literal_eval 会失败，需剥掉 Namespace( ) 外壳再求值。
    """
    p = os.path.join(model_path, 'cfg_args')
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding='utf-8') as f:
            raw = f.read().strip()
    except Exception:
        return {}
    body = raw
    if body.startswith('Namespace(') and body.endswith(')'):
        body = body[len('Namespace('):-1]
    import ast
    try:
        node = ast.parse('dict(%s)' % body, mode='eval')
        # globals 必须提供 dict，否则空 __builtins__ 会 NameError
        return dict(eval(compile(ast.fix_missing_locations(node),
                                 '<cfg>', 'eval'),
                         {'__builtins__': {'dict': dict}}, {}))
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser(description='细长结构掩膜分区评测')
    ap.add_argument('-m', '--model', required=True, help='训练输出目录')
    ap.add_argument('-s', '--source', required=True, help='数据源目录')
    ap.add_argument('--masks', required=True, help='掩膜目录')
    ap.add_argument('-i', '--images', default=None,
                    help='images 子目录。默认自动读 cfg_args，与训练一致')
    ap.add_argument('--iteration', type=int, default=-1)
    ap.add_argument('--split', default='test')
    ap.add_argument('--vis', default=None, help='保存前 3 个视角的可视化')
    ap.add_argument('--out', default=None, help='结果 JSON 输出路径')
    ap.add_argument('-r', '--resolution', type=int, default=None,
                    help='降采样倍数。默认自动读 cfg_args，与训练一致。'
                         '必须与训练相同，否则指标失真且不报错')
    ap.add_argument('--patch', type=int, default=64,
                    help='局部指标 patch 边长（默认 64，自动收敛到 ≤ 图像1/3）。'
                         '实测掩膜占比仅 0.67%%-2.6%%，patch=64 时掩膜内 patch '
                         '的细长像素占比约为对照区的 29 倍，区分度最好；'
                         '128 富集度减半，32 则 LPIPS 的 VGG 深层特征退化')
    ap.add_argument('--n-patch', type=int, default=64,
                    help='每区域每视角采样 patch 数（默认 64）')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    # 自动继承训练配置：这是防止"评测分辨率与训练不一致"的唯一可靠办法。
    # 人工传参漏一个 -r 就会得到差 6 dB 的假结果且不报错（已实际踩过）。
    tcfg = read_train_cfg(args.model)
    if args.images is None:
        args.images = tcfg.get('images') or 'images'
        print('[eval_masked] images 自动取自 cfg_args: {}'.format(args.images))
    elif tcfg.get('images') and tcfg['images'] != args.images:
        print('[eval_masked] 警告: 命令行 -i {} 与训练时 cfg_args 记录的 {} '
              '不一致，指标可能失真'.format(args.images, tcfg['images']))
    if args.resolution is None:
        args.resolution = tcfg.get('resolution')
        if args.resolution in (None, -1):
            args.resolution = -1
        print('[eval_masked] resolution 自动取自 cfg_args: {}'.format(
            args.resolution))
    elif tcfg.get('resolution') is not None and \
            tcfg['resolution'] != args.resolution:
        print('[eval_masked] 警告: 命令行 -r {} 与训练时 cfg_args 记录的 {} '
              '不一致，指标可能失真'.format(args.resolution,
                                            tcfg['resolution']))
    if not tcfg:
        print('[eval_masked] 警告: {} 下没有 cfg_args 或解析失败，'
              '无法确认训练分辨率，本次结果的口径存疑'.format(args.model))

    rows, agg = evaluate(args.model, args.source, args.masks, args.images,
                         args.iteration, args.split, args.vis, None,
                         args.resolution, args.patch, args.n_patch, args.seed)

    print('\n视角数 {}，掩膜平均占比 {:.2f}%，对照区 {:.2f}%，patch {}px'.format(
        agg['n_views'], agg['mask_ratio'] * 100, agg['ctrl_ratio'] * 100,
        agg['patch_size']))
    print()
    _print_block('PSNR', agg, 'psnr_all', 'psnr_in', 'psnr_ctrl', 'psnr_out',
                 'gap_psnr', 'gap_psnr_out', unit=' (dB)')
    _print_block('SSIM', agg, 'ssim_all', 'ssim_in', 'ssim_ctrl', 'ssim_out',
                 'gap_ssim', 'gap_ssim_out')
    _print_block('LPIPS', agg, 'lpips_all', 'lpips_in', 'lpips_ctrl',
                 'lpips_out', 'gap_lpips', 'gap_lpips_out',
                 better_high=False)
    print('掩膜加权 PSNR（逐像素精确，不裁剪）: 内 {:.4f} / 对照 {:.4f} / '
          '外 {:.4f}'.format(agg['psnr_in_w'], agg['psnr_ctrl_w'],
                             agg['psnr_out_w']))

    if args.out:
        d = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(d, exist_ok=True)
        # images 目录与实际渲染分辨率必须写进 JSON。
        # 之前漏记这两项，导致"A0 基线比官方低 3.7 dB"时无法判断是
        # 训练分辨率不对还是评测分辨率不对，只能靠推理猜。
        # render_hw 取第一个评测视角的 (H, W)，是渲染真正使用的像素尺寸。
        render_hw = None
        if rows:
            hw = rows[0].get('render_hw')
            if hw:
                render_hw = list(hw)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump({'agg': agg, 'per_view': rows,
                       'config': {'model': args.model, 'source': args.source,
                                  'masks': args.masks,
                                  'images': args.images,
                                  'iteration': args.iteration,
                                  'resolution': args.resolution,
                                  'render_hw': render_hw,
                                  'patch': args.patch,
                                  'n_patch': args.n_patch}},
                      f, ensure_ascii=False, indent=2)
        print('->', args.out)


if __name__ == '__main__':
    main()
