"""区域限定的 SSIM / LPIPS 判别力检验（docs/thin_absolute.md 的 E 判据）。

问的不是"方法好不好"，而是"这个指标在细长区和边缘区之间分得开吗"。
所以只在 R0 基线上跑，方法尚不存在，结论不可能被结果牵着走。

一次产出三组，缺一组都无法归因：
  待测  区域 SSIM、区域 LPIPS
  阴性  区域 PSNR  —— 已知无量程（-0.427/+0.309 dB，同向约 50%），
        若脚本把它判成有量程，就是区域统计写错了
  阳性  区域 recall —— 已知有量程（低 12.6~18.0 个点，同向 40/40），
        与 geothin_*.json 对不上说明掩膜或视角集合变了

区域 SSIM 的做法：全图算 ssim_map（11x11 高斯窗，公式同官方 loss_utils），
不 mean，在掩膜内取均值。不能"只把 mask 内像素抠出来算 SSIM" ——
窗口会跨到掩膜外，抠出来就不是 SSIM 了。

区域 LPIPS 的做法：官方 lpipsPyTorch 的 forward 里 l(d).mean((2,3)) 把空间维
直接平均掉了，拿不到 map。这里复用它的 net 与 lin 权重，自己留下各层
空间 map，双线性上采样回输入分辨率后逐层相加，再在掩膜内取均值。
退化到全图时须与官方整图值对上（E2 自检），否则空间分解有误。
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_REPO = os.path.join(os.path.dirname(_HERE), 'gaussian-splatting')

from geo_thin import dilate, mask_scores, available_iters  # noqa: E402
import ridge_profile as RP  # noqa: E402

# E3 的解释标尺：合成线被已知 sigma 的高斯模糊后，峰值对比度保留率与
# 半高宽膨胀比。由 _check_profile.py 实测，用来把真实基线的 E3 数字换算成
# "等效模糊 sigma"。细线比粗线敏感得多（sigma=1 时 2px 保留 0.644、
# 5px 保留 0.944），这本身就是细长结构更难的机制。
BLUR_SCALE = {2: [(0.0, 1.000, 1.000), (1.0, 0.644, 1.435),
                  (2.0, 0.372, 2.475)],
              3: [(0.0, 1.000, 1.000), (1.0, 0.700, 1.250),
                  (2.0, 0.478, 1.769)],
              5: [(0.0, 1.000, 1.000), (1.0, 0.944, 1.028),
                  (2.0, 0.678, 1.212)]}


def equiv_blur(keep, width=2):
    """由对比保留率反查等效模糊 sigma，线性插值；超出表范围返回边界值。"""
    tbl = BLUR_SCALE.get(int(round(width)), BLUR_SCALE[2])
    for (s0, k0, _), (s1, k1, _) in zip(tbl, tbl[1:]):
        if k1 <= keep <= k0:
            t = (k0 - keep) / max(k0 - k1, 1e-9)
            return s0 + t * (s1 - s0)
    return tbl[0][0] if keep > tbl[0][1] else tbl[-1][0]


def ssim_map(x, y, window_size=11):
    """返回逐像素 SSIM map（1,3,H,W）。公式与 utils/loss_utils.py 对齐：
    11x11 高斯窗 sigma=1.5，C1=0.01^2，C2=0.03^2，padding=5，groups=3。
    官方在最后 .mean()，这里把 mean 留给调用方按掩膜做。"""
    from math import exp
    ch = x.size(-3)
    g = torch.Tensor([exp(-(i - window_size // 2) ** 2 / (2 * 1.5 ** 2))
                      for i in range(window_size)])
    g = (g / g.sum()).unsqueeze(1)
    w = g.mm(g.t()).unsqueeze(0).unsqueeze(0)
    w = w.expand(ch, 1, window_size, window_size).contiguous()
    w = w.to(x.device).type_as(x)
    pad = window_size // 2
    mu1 = F.conv2d(x, w, padding=pad, groups=ch)
    mu2 = F.conv2d(y, w, padding=pad, groups=ch)
    mu1_sq, mu2_sq, mu12 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    s1 = F.conv2d(x * x, w, padding=pad, groups=ch) - mu1_sq
    s2 = F.conv2d(y * y, w, padding=pad, groups=ch) - mu2_sq
    s12 = F.conv2d(x * y, w, padding=pad, groups=ch) - mu12
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu12 + C1) * (2 * s12 + C2))
            / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2)))


class SpatialLPIPS:
    """官方 lpipsPyTorch 的权重，保留空间 map。"""

    def __init__(self, net_type='vgg', device='cuda'):
        if _REPO not in sys.path:
            sys.path.insert(0, _REPO)
        from lpipsPyTorch.modules.networks import get_network, LinLayers
        from lpipsPyTorch.modules.utils import get_state_dict
        self.net = get_network(net_type).to(device)
        self.lin = LinLayers(self.net.n_channels_list).to(device)
        self.lin.load_state_dict(get_state_dict(net_type, '0.1'))
        self.device = device

    @torch.no_grad()
    def maps(self, x, y):
        """返回 (1,1,H,W) 的 LPIPS 空间 map。各层上采样后相加，
        与官方 sum(mean) 的差别只在 mean 与 interpolate 的交换顺序。"""
        H, W = x.shape[-2:]
        fx, fy = self.net(x), self.net(y)
        tot = None
        for d, l in zip([(a - b) ** 2 for a, b in zip(fx, fy)], self.lin):
            m = F.interpolate(l(d), size=(H, W), mode='bilinear',
                              align_corners=False)
            tot = m if tot is None else tot + m
        return tot


def region_mean(m, mask_t):
    """在掩膜内取均值。m 可是 (1,C,H,W)，按通道先平均再按掩膜平均。"""
    if mask_t.sum() <= 0:
        return float('nan')
    v = m.mean(1, keepdim=True)[0, 0]
    return float(v[mask_t].mean())


def region_psnr_t(gt, pred, mask_t):
    """只在掩膜内算 PSNR，口径同 geo_thin.region_psnr（三通道一起）。"""
    if mask_t.sum() <= 0:
        return float('nan')
    d = ((gt - pred) ** 2)[0].permute(1, 2, 0)[mask_t]
    mse = float(d.mean())
    return float('inf') if mse <= 0 else float(10.0 * np.log10(1.0 / mse))


def signrank(d, sd_floor=1e-9):
    """配对 Wilcoxon 符号秩（正态近似，双侧），作用在已配对相减的差值上。

    judge() 与 A1' 残差块共用这一份。残差差距本身已经是"实测差距减对照
    差距"，没有 thin/edge 两列可比，但判定口径必须与主表逐字一致，
    否则两张表的 z 不可比，而 A1' 的门槛正是照抄主表口径定的。
    """
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        nan = float('nan')
        return dict(n=int(n), gap=nan, sd_paired=sd_floor, same_dir=0,
                    same_frac=nan, z=0.0, has_range=False,
                    gap_lo=nan, gap_hi=nan)
    rk = np.argsort(np.argsort(np.abs(d))) + 1.0
    wp = float(rk[d > 0].sum())
    mu = n * (n + 1) / 4.0
    sg = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    same = int((d > 0).sum())
    return dict(n=int(n), gap=float(d.mean()),
                sd_paired=max(float(d.std(ddof=1)), sd_floor),
                same_dir=same, same_frac=same / float(n),
                z=float((wp - mu) / sg) if sg > 0 else 0.0,
                has_range=bool(abs(float((wp - mu) / sg)) > 1.96),
                gap_lo=float(d.min()), gap_hi=float(d.max()))


def judge(rows, key, sd_floor=1e-9):
    """E1 判据：配对 Wilcoxon 符号秩 |z| > 1.96（p<0.05）。

    原门槛"差距 >= 1.5 x 组内 sd"已于 2026-10-01 作废：它连阳性对照都过不去
    （zither_M 的 recall 比值 1.32 < 1.5 被判成无量程），1.5 是跨场景错配
    算出来的。thin 与 edge 是同一视角上的配对观测，本该用配对检验；
    新门槛是标准统计量，且由对照组夹定（recall 须过、psnr 须不过），
    标定时未看任何待测量。组内 sd 与比值仍然打印，只是不再参与判定。

    差距的符号按"细长更差"为正：PSNR/SSIM 越大越好，取 edge - thin；
    LPIPS 越小越好，取 thin - edge。recall 同 SSIM。
    """
    # 差距符号一律按"细长更差为正"：越大越好的量取 edge-thin，
    # 越小越好的量（lpips、fwhm_swell）取 thin-edge。
    sign = -1.0 if key in ('lpips', 'fwhm_swell') else 1.0
    nan = float('nan')
    t = np.array([r['thin'].get(key, nan) for r in rows], dtype=float)
    e = np.array([r['edge'].get(key, nan) for r in rows], dtype=float)
    ok = np.isfinite(t) & np.isfinite(e)
    t, e = t[ok], e[ok]
    d = sign * (e - t)
    sr = signrank(d, sd_floor)
    sd = max(float(t.std(ddof=1)), float(e.std(ddof=1)), sd_floor)
    out = dict(key=key, thin=float(t.mean()), edge=float(e.mean()), sd=sd,
               ratio=abs(sr['gap']) / sd,
               ratio_paired=abs(sr['gap']) / sr['sd_paired'])
    out.update(sr)
    return out


def ctrl_gap(RT, g_gray, g_thin, g_edge, k_sigma, max_width, tol,
             k_thin, k_edge):
    """A1' 对照：把 GT 自己衰减到实测的对比保留率，当成"零结构误差的
    渲染图"，量出光度衰减单独能造出多大的 edge-thin 差距。

    两组各做一次**全图**均匀衰减（细长组用它自己的 amp_keep、边缘组用
    边缘的），各自只取对应掩膜内的 recall。不在同一张图上按掩膜分区
    衰减 —— 那会在掩膜边界造出人工台阶，脊检测会在边界上产生伪响应，
    把对照组本身污染掉。attenuate 直接从 thin_threshold 导入，口径必须
    和 B 表逐字一致，否则残差减出来的东西没有意义。
    """
    from thin_threshold import attenuate
    gf = g_gray.astype(np.float32) / 255.
    out, cache = {}, {}
    for grp, gm, k in (('thin', g_thin, k_thin), ('edge', g_edge, k_edge)):
        if not np.isfinite(k):
            out[grp] = float('nan')
            continue
        # 两组 amp_keep 差不到 0.005 时共用一次衰减，省一次 scalespace
        key = round(float(k), 3)
        if key not in cache:
            # k>=1 必须短路：base+1.0*(gf-base) 不是浮点恒等，残差经量化
            # 会掉 0.9 个点，信度上界就不是 1.0000 了（实测 0.9906）。
            att = gf if key >= 1.0 else attenuate(gf, key)
            # 量化用 rint 不用截断：截断系统性少掉 1 LSB，把对照差距压小
            # 0.006~0.010，等于把残差虚高同样的量，而 A1' 门槛只有 0.03。
            a8 = np.clip(np.rint(att * 255), 0, 255).astype(np.uint8)
            a_t, _, a_r = RT.thin_mask(a8, k_sigma, max_width)
            cache[key] = (a_t, RT.edge_mask(a8, r=a_r))
        am = cache[key][0 if grp == 'thin' else 1]
        out[grp] = mask_scores(gm, am, tol)['recall']
    return out


def eval_iteration(model, source, images_sub, iteration, resolution,
                   max_views=None, tol=2.0, max_width=6.0, net='vgg'):
    """在一个存盘点上，对每个测试视角算 thin/edge 两组的四个量。"""
    from eval_masked import build_scene
    from gaussian_renderer import render
    import ridge_thin as RT

    k_sigma, _ = RT.calibrate()
    scene, gaussians, pipe, _ = build_scene(
        model, source, images_sub, iteration, resolution)
    bg = torch.tensor([0., 0., 0.], dtype=torch.float32, device='cuda')
    views = scene.getTestCameras()
    if max_views:
        views = views[:max_views]
    lp = SpatialLPIPS(net)

    rows, checks = [], []
    with torch.no_grad():
        for view in views:
            out = render(view, gaussians, pipe, bg,
                         use_trained_exp=False, separate_sh=False)
            pred = out['render'].clamp(0, 1).unsqueeze(0)
            gt = view.original_image[:3].clamp(0, 1).cuda().unsqueeze(0)
            g8 = (gt[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            r8 = (pred[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            g_gray = cv2.cvtColor(g8, cv2.COLOR_RGB2GRAY)
            r_gray = cv2.cvtColor(r8, cv2.COLOR_RGB2GRAY)
            # 掩膜一律以 GT 定区域，口径与 geo_thin 完全一致
            g_thin, _, g_r = RT.thin_mask(g_gray, k_sigma, max_width)
            g_edge = RT.edge_mask(g_gray, r=g_r)
            r_thin, _, r_r = RT.thin_mask(r_gray, k_sigma, max_width)
            r_edge = RT.edge_mask(r_gray, r=r_r)

            smap = ssim_map(gt, pred)
            # 输入范围必须跟官方 metrics.py 一致：它喂 tf.to_tensor 的 [0,1]，
            # BaseNet.z_score 直接减 mean 除 std。喂 [-1,1] 数值会整体偏掉，
            # 与回传的 LPIPS 不可比。
            lmap = lp.maps(gt, pred)
            rec = {'name': view.image_name}
            for grp, gm, rm in (('thin', g_thin, r_thin),
                                ('edge', g_edge, r_edge)):
                md = dilate(gm, tol)
                mt = torch.from_numpy(md).to(smap.device)
                s = mask_scores(gm, rm, tol)
                s['psnr'] = region_psnr_t(gt, pred, mt)
                s['ssim'] = region_mean(smap, mt)
                s['lpips'] = region_mean(lmap, mt)
                # E3：剖面用**未膨胀**的 gm（脊像素本身），位置与法向取自 GT
                pf = RP.measure(g_gray.astype(np.float32) / 255.,
                                r_gray.astype(np.float32) / 255., gm, g_r)
                if pf is not None:
                    mg, mr = (float(np.median(pf['amp_gt'])),
                              float(np.median(pf['amp_rd'])))
                    wg, wr = (float(np.median(pf['fwhm_gt'])),
                              float(np.median(pf['fwhm_rd'])))
                    s.update(n_prof=pf['n'], amp_gt=mg, amp_rd=mr,
                             fwhm_gt=wg, fwhm_rd=wr,
                             amp_keep=mr / max(mg, 1e-9),
                             fwhm_swell=wr / max(wg, 1e-9))
                    s['equiv_blur'] = equiv_blur(s['amp_keep'], wg)
                rec[grp] = s
            # A1' 对照必须用这个视角自己的 amp_keep，不是场景均值 ——
            # 组均值插值会把视角间的衰减差异抹平，残差跟着偏。
            cg = ctrl_gap(RT, g_gray, g_thin, g_edge, k_sigma,
                          max_width, tol,
                          rec['thin'].get('amp_keep', float('nan')),
                          rec['edge'].get('amp_keep', float('nan')))
            rec['ctrl'] = cg
            rec['resid'] = float(
                (rec['edge']['recall'] - rec['thin']['recall'])
                - (cg['edge'] - cg['thin']))
            rows.append(rec)

            # E2 自检：掩膜全 True 时须回到官方整图值。
            # 对比对象必须是**另一份实现**，拿 smap.mean() 比就是同义反复。
            if len(checks) < 3:
                full = torch.ones(g_gray.shape, dtype=torch.bool,
                                  device=smap.device)
                checks.append(dict(
                    name=view.image_name,
                    ssim_region=region_mean(smap, full),
                    ssim_official=official_ssim(gt, pred),
                    lpips_region=region_mean(lmap, full),
                    lpips_official=official_lpips(gt, pred, net)))
    return rows, checks, k_sigma


def official_ssim(gt, pred):
    """官方 SSIM。优先 loss_utils（可能 import fused_ssim 失败），
    退到 local_metrics 的对齐实现 —— 两者都不是本文件的 ssim_map。"""
    try:
        if _REPO not in sys.path:
            sys.path.insert(0, _REPO)
        from utils.loss_utils import ssim as off
        return float(off(pred, gt))
    except Exception:
        import local_metrics as LM
        return float(LM.ssim(pred, gt))


def official_lpips(gt, pred, net='vgg'):
    """官方 lpipsPyTorch 的整图 LPIPS，口径同 metrics.py。"""
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    from lpipsPyTorch import lpips as off
    return float(off(pred, gt, net_type=net))


def report_resid(rows):
    """A1' 残差差距。判据 2026-10-07 写死：|z| > 1.96 且残差 >= 0.03。

    0.03 照抄 A1 原来的 3 点口径，没有重新标定 —— 换的是被判定的量
    （从原值差距换成扣掉光度衰减后的残差），不是门槛。

    可解释比例只打印不判定：D5 的 0.50 是在看过 2026-10-03~07 那五个
    场景之后定的，对那五场不具备跑前写死的效力，只能前瞻性用于下一批。
    """
    meas = np.array([r['edge']['recall'] - r['thin']['recall']
                     for r in rows], dtype=float)
    ctl = np.array([r['ctrl']['edge'] - r['ctrl']['thin']
                    for r in rows], dtype=float)
    sr = signrank([r['resid'] for r in rows])
    ok = np.isfinite(meas) & np.isfinite(ctl)
    mm = float(meas[ok].mean()) if ok.any() else float('nan')
    cm = float(ctl[ok].mean()) if ok.any() else float('nan')
    expl = cm / mm if abs(mm) > 1e-9 else float('nan')
    ok_a1 = bool(sr['has_range'] and sr['gap'] >= 0.03)
    print('\nA1\' 残差差距（实测 − 同衰减水平下的对照，逐视角配对）')
    print('  实测差距 %+.4f   对照差距 %+.4f   残差 %+.4f   配对sd %.4f'
          % (mm, cm, sr['gap'], sr['sd_paired']))
    print('  z=%+.2f   同向 %d/%d   残差区间 [%+.4f, %+.4f]'
          % (sr['z'], sr['same_dir'], sr['n'], sr['gap_lo'], sr['gap_hi']))
    print('  可解释比例 %.1f%%（D5 参考 <=50%%，只对下一批生效，此处不判定）'
          % (expl * 100))
    # 残差的配对 sd 比原值差距大得多时，FAIL 可能只是功率不足而非没效应。
    # 对照用的是逐视角 amp_keep，它在视角间的离散直接按斜率(~0.77)放大进
    # 残差，所以这两行必须打出来，否则 A1' 的 FAIL 无法归因。
    for grp in ('thin', 'edge'):
        kk = np.array([r[grp].get('amp_keep', float('nan'))
                       for r in rows], dtype=float)
        kk = kk[np.isfinite(kk)]
        if len(kk) > 1:
            print('  对照用 k(%s) %.3f±%.3f  范围 [%.2f, %.2f]%s'
                  % (grp, kk.mean(), kk.std(ddof=1), kk.min(), kk.max(),
                     '  注意: 有视角 >1，该组不衰减' if kk.max() > 1 else ''))
    print('  A1\' (|z|>1.96 且残差>=0.03):', 'PASS' if ok_a1 else 'FAIL')
    out = dict(meas=mm, ctrl=cm, explained=expl, a1p_pass=ok_a1)
    out.update(sr)
    return out


def report(tag, it, rows, checks, jd):
    print('\n' + '=' * 68)
    print('%s  iter=%d  视角数=%d' % (tag, it, len(rows)))
    print('=' * 68)
    print('\nE2 空间分解自检（掩膜全 True 应回到官方整图值）')
    print('%-18s %12s %12s %10s' % ('视角', '区域统计', '官方', '差'))
    for c in checks:
        for k in ('ssim', 'lpips'):
            a, b = c['%s_region' % k], c['%s_official' % k]
            print('%-18s %12.6f %12.6f %10.2e  %s'
                  % (c['name'] + '/' + k, a, b, abs(a - b), k))
    tolz = {'ssim': 1e-3, 'lpips': 1e-2}
    e2 = all(abs(c['%s_region' % k] - c['%s_official' % k]) <= tolz[k]
             for c in checks for k in ('ssim', 'lpips'))
    print('E2:', 'PASS' if e2 else 'FAIL —— 以下结论一律不可用')

    print('\n判别力（细长 vs 边缘，差距按"细长更差"为正；判定看 Wilcoxon z）')
    print('%-8s %9s %9s %9s %9s %8s %8s %7s %6s'
          % ('量', '细长', '边缘', '差距', '配对sd', '组内sd', 'z',
             '同向', '量程'))
    for j in jd:
        print('%-8s %9.4f %9.4f %+9.4f %9.4f %8.4f %+8.2f %4d/%-3d %6s'
              % (j['key'], j['thin'], j['edge'], j['gap'], j['sd_paired'],
                 j['sd'], j['z'], j['same_dir'], j['n'],
                 'YES' if j['has_range'] else 'no'))
    rsd = report_resid(rows)
    g = {j['key']: j for j in jd}
    print('\n判据（docs/thin_absolute.md，2026-10-01 跑前写死）')
    print('  E0 阴性 psnr  须无量程 :',
          'PASS' if not g['psnr']['has_range'] else 'FAIL 区域统计可疑')
    print('  E+ 阳性 recall 须有量程 :',
          'PASS' if g['recall']['has_range'] else 'FAIL 掩膜或视角集合变了')
    print('  E1 待测 ssim  :', 'YES' if g['ssim']['has_range'] else 'no')
    print('  E1 待测 lpips :', 'YES' if g['lpips']['has_range'] else 'no')

    print('\nE3 诊断（不作判据）：脊剖面 —— 线是被擦掉了还是被糊了')
    print('%-6s %8s %8s %8s %8s %9s %9s %9s'
          % ('组', 'amp_gt', 'amp_rd', 'fwhm_gt', 'fwhm_rd', '对比保留',
             '宽度膨胀', '等效模糊σ'))
    import numpy as _np
    for grp in ('thin', 'edge'):
        vs = [r[grp] for r in rows if 'amp_keep' in r[grp]]
        if not vs:
            print('%-6s  无剖面数据' % grp)
            continue
        m = {k: float(_np.median([v[k] for v in vs]))
             for k in ('amp_gt', 'amp_rd', 'fwhm_gt', 'fwhm_rd',
                       'amp_keep', 'fwhm_swell', 'equiv_blur')}
        print('%-6s %8.4f %8.4f %8.2f %8.2f %9.3f %9.3f %9.2f'
              % (grp, m['amp_gt'], m['amp_rd'], m['fwhm_gt'], m['fwhm_rd'],
                 m['amp_keep'], m['fwhm_swell'], m['equiv_blur']))
    for j in jd:
        if j['key'] in ('amp_keep', 'fwhm_swell'):
            print('  %-11s 细长 %.3f  边缘 %.3f  差 %+.3f  '
                  '同向 %d/%d  比值 %.2f'
                  % (j['key'], j['thin'], j['edge'], j['gap'],
                     j['same_dir'], j['n'], j['ratio']))
    return e2, rsd


def main():
    ap = argparse.ArgumentParser(description='区域 SSIM/LPIPS 判别力检验')
    ap.add_argument('-m', '--model', required=True)
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('-r', '--resolution', type=int, default=1)
    ap.add_argument('--iters', type=int, nargs='*', default=None)
    ap.add_argument('--tol', type=float, default=2.0)
    ap.add_argument('--max_width', type=float, default=6.0)
    ap.add_argument('--max_views', type=int, default=None)
    ap.add_argument('--net', default='vgg', choices=['vgg', 'alex', 'squeeze'])
    ap.add_argument('--out', default=None, help='默认 results/thinperc_<tag>.txt')
    args = ap.parse_args()

    tag = os.path.basename(os.path.normpath(args.model))
    out = args.out or os.path.join(os.path.dirname(_HERE), 'results',
                                   'thinperc_%s.txt' % tag)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    from selfcap_diag import Tee
    sys.stdout = Tee(out)

    its = args.iters or available_iters(args.model)
    if not its:
        print('没有存盘点：', os.path.join(args.model, 'point_cloud'))
        return
    allres = {}
    for it in its:
        rows, checks, k_sigma = eval_iteration(
            args.model, args.source, args.images, it, args.resolution,
            args.max_views, args.tol, args.max_width, args.net)
        keys = ['recall', 'psnr', 'ssim', 'lpips']
        if any('amp_keep' in r['thin'] for r in rows):
            keys += ['amp_keep', 'fwhm_swell']
        jd = [judge(rows, k) for k in keys]
        e2, rsd = report(tag, it, rows, checks, jd)
        allres[str(it)] = dict(judge=jd, checks=checks, e2_pass=e2,
                               a1_prime=rsd, k_sigma=k_sigma,
                               per_view=rows)
    with open(out.replace('.txt', '.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(model=args.model, source=args.source, tol=args.tol,
                       net=args.net, res=allres), f, ensure_ascii=False,
                  indent=1)
    print('\n落盘:', out, '和同名 .json')


if __name__ == '__main__':
    main()
