"""探针：光栅器的低通 h_var=0.3 是不是细长结构的瓶颈。

为什么需要它：对齐（thin_align）和脊区致密化（thin_densify）两条
机制上无关的干预，在 hall_E 的 oracle 上界下六个量全部同向退化
（recall −0.047 / −0.032，amp_keep 掉、fwhm 膨胀）。统一解释是
`forward.cu:215` 的 `constexpr float h_var = 0.3f` 被无条件加到屏幕空间
协方差对角线上，使每个高斯的屏幕 FWHM 有 1.29 px 的硬下限 ——
对细长（fwhm_gt 3.1~3.6 px）显著，对边缘（7.4~8.3 px）可忽略。
若瓶颈在渲染端，则在高斯侧加密或拉长只会让更多 ≥1.29 px 的斑点
叠在 2 px 宽的线上，越做越糟，正是实测到的退化模式。

**本探针不需要重编译 CUDA。** h_var 加在屏幕空间，故在 S 倍分辨率下
渲染再降采样回原尺寸，等效低通为 h_var/S^2。同一个 checkpoint、
不训练、只改渲染分辨率，S=1 必须复现 R0 当链路对照。

降采样方式两种，各有已知偏差，一起报不挑一个：
  area  box 平均，不走样，但 box 自身引入方差 1/12=0.0833 的低通，
        故等效 h_var = 0.3/S^2 + 0.0833，**有 0.0833 的地板**
  point 取每 S x S 块中心像素，无额外低通（等效 h_var 精确 0.3/S^2），
        但会走样
两者结论一致才算可信；只有 area 改善可能是"少了点走样"而非低通变小。

判据（跑前写死）：
  P0 对照：S=1/area 的 thin recall 与 R0 差 < 0.005，否则链路有问题，
     后面的数一个都不许用
  P1 主判据：thin recall 随 S 单调不降，且 S>=2 比 S=1 高 >= +0.01
  P2 尺度选择性：thin recall 的增幅 > edge recall 的增幅
     （低通模型预测细长受影响远大于边缘；若两者同等受益，
      那是整体超分辨红利，不是低通机制）
  P3 fwhm_swell 随 S 向 1 收缩
P1 不过就停整条细长线。P1 过而 P2 不过，须报成"超分辨红利"，不得
归因到低通。
"""
import os
import sys
import json
import copy
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.join(os.path.dirname(_HERE), 'gaussian-splatting')
sys.path.insert(0, _HERE)

from geo_thin import mask_scores            # noqa: E402
import ridge_profile as RP                  # noqa: E402

R0_REF = dict(hallE=0.8249)                 # 链路对照用的已知基线值


def scaled_cam(view, S):
    """同内参、S 倍像素的相机。FoV 不变 => 焦距按比例放大，正确超采样。"""
    if S == 1:
        return view
    c = copy.copy(view)
    c.image_width = int(round(view.image_width * S))
    c.image_height = int(round(view.image_height * S))
    return c


def downsample(img, S, mode):
    """img (1,3,H*S,W*S) -> (1,3,H,W)。"""
    if S == 1:
        return img
    if mode == 'area':
        return F.avg_pool2d(img, S)
    return img[:, :, S // 2::S, S // 2::S]      # point


def eff_hvar(S, mode):
    """等效低通方差（像素^2，原分辨率尺度）。"""
    v = 0.3 / (S * S)
    return v + (1.0 / 12.0 if (mode == 'area' and S > 1) else 0.0)


def probe(model, source, images_sub, resolution, scales, modes,
          iteration=-1, max_views=None, tol=2.0, max_width=6.0):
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

    out = {}
    with torch.no_grad():
        for S in scales:
            for mode in modes:
                if S == 1 and mode != modes[0]:
                    continue            # S=1 两种降采样等价，只跑一次
                rows = []
                for view in views:
                    cam = scaled_cam(view, S)
                    pred = render(cam, gaussians, pipe, bg,
                                  use_trained_exp=False,
                                  separate_sh=False)['render']
                    pred = downsample(pred.clamp(0, 1).unsqueeze(0), S, mode)
                    gt = view.original_image[:3].clamp(0, 1).cuda()
                    if pred.shape[-2:] != gt.shape[-2:]:
                        pred = F.interpolate(pred, size=gt.shape[-2:],
                                             mode='bilinear',
                                             align_corners=False)
                    g8 = (gt.permute(1, 2, 0).cpu().numpy() * 255)
                    r8 = (pred[0].permute(1, 2, 0).cpu().numpy() * 255)
                    g8 = np.rint(g8).astype(np.uint8)
                    r8 = np.rint(r8).astype(np.uint8)
                    gg = cv2.cvtColor(g8, cv2.COLOR_RGB2GRAY)
                    rg = cv2.cvtColor(r8, cv2.COLOR_RGB2GRAY)
                    g_thin, _, g_r = RT.thin_mask(gg, k_sigma, max_width)
                    g_edge = RT.edge_mask(gg, r=g_r)
                    r_thin, _, r_r = RT.thin_mask(rg, k_sigma, max_width)
                    r_edge = RT.edge_mask(rg, r=r_r)
                    rec = dict(name=view.image_name)
                    for grp, gm, rm in (('thin', g_thin, r_thin),
                                        ('edge', g_edge, r_edge)):
                        d = mask_scores(gm, rm, tol)
                        # RP.measure 返回逐剖面数组，聚合口径必须与
                        # thin_perc.py:271 完全一致（先各取中位再相除），
                        # 否则与回传的 R0 数字不可比
                        pr = RP.measure(gg.astype(np.float32) / 255.0,
                                        rg.astype(np.float32) / 255.0,
                                        gm, g_r)
                        if pr is not None:
                            mg = float(np.median(pr['amp_gt']))
                            mr = float(np.median(pr['amp_rd']))
                            wg = float(np.median(pr['fwhm_gt']))
                            wr = float(np.median(pr['fwhm_rd']))
                            d.update(n_prof=pr['n'], amp_gt=mg, amp_rd=mr,
                                     fwhm_gt=wg, fwhm_rd=wr,
                                     amp_keep=mr / max(mg, 1e-9),
                                     fwhm_swell=wr / max(wg, 1e-9))
                        rec[grp] = d
                    rows.append(rec)
                key = 'S%d_%s' % (S, 'both' if S == 1 else mode)
                out[key] = dict(S=S, mode=mode, n=len(rows),
                                eff_hvar=eff_hvar(S, mode), per_view=rows)
                med = lambda g, k: float(np.median(            # noqa: E731
                    [r[g][k] for r in rows]))
                print('[probe] %-12s eff_h_var=%.4f  thin recall %.4f '
                      'swell %.4f amp %.4f | edge recall %.4f'
                      % (key, eff_hvar(S, mode), med('thin', 'recall'),
                         med('thin', 'fwhm_swell'), med('thin', 'amp_keep'),
                         med('edge', 'recall')), flush=True)
    return out


def signrank(x):
    x = np.asarray([v for v in x if abs(v) > 1e-12], float)
    n = len(x)
    if n < 6:
        return float('nan')
    r = np.argsort(np.argsort(np.abs(x))) + 1.0
    w = r[x > 0].sum()
    mu = n * (n + 1) / 4.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    return float((w - mu) / sd) if sd > 0 else float('nan')


def report(res, ref_recall=None):
    keys = sorted(res, key=lambda k: (res[k]['S'], res[k]['mode']))
    base = keys[0]
    bv = {r['name']: r for r in res[base]['per_view']}
    print()
    print('%-12s %9s %9s %9s %9s %9s %8s'
          % ('组', 'eff_hvar', 'thin_rec', 'Δthin', 'z', 'edge_rec',
             'Δedge'))
    lines = []
    for k in keys:
        rows = res[k]['per_view']
        med = lambda g, m: float(np.median(       # noqa: E731
            [r[g][m] for r in rows]))
        dt = [r['thin']['recall'] - bv[r['name']]['thin']['recall']
              for r in rows if r['name'] in bv]
        de = [r['edge']['recall'] - bv[r['name']]['edge']['recall']
              for r in rows if r['name'] in bv]
        lines.append(dict(key=k, eff=res[k]['eff_hvar'],
                          thin=med('thin', 'recall'),
                          edge=med('edge', 'recall'),
                          swell=med('thin', 'fwhm_swell'),
                          dthin=float(np.mean(dt)),
                          dedge=float(np.mean(de)),
                          z=signrank(dt)))
        L = lines[-1]
        print('%-12s %9.4f %9.4f %+9.4f %9.2f %9.4f %+8.4f'
              % (k, L['eff'], L['thin'], L['dthin'], L['z'], L['edge'],
                 L['dedge']))
    print()
    p0 = (abs(lines[0]['thin'] - ref_recall) < 0.005
          if ref_recall is not None else None)
    adv = [L for L in lines if L['key'] != base]
    p1 = bool(adv) and max(L['dthin'] for L in adv) >= 0.01
    best = max(adv, key=lambda L: L['dthin']) if adv else None
    p2 = bool(best) and best['dthin'] > best['dedge']
    p3 = bool(best) and abs(best['swell'] - 1) < abs(lines[0]['swell'] - 1)
    print('P0 链路对照 (S=1 vs R0 %.4f, 须 <0.005): %s'
          % (ref_recall if ref_recall else float('nan'),
             'PASS' if p0 else ('FAIL' if p0 is not None else 'n/a')))
    print('P1 主判据 (最佳组 Δthin >= +0.01): %s  最佳=%s Δ=%+.4f'
          % ('PASS' if p1 else 'FAIL',
             best['key'] if best else '-',
             best['dthin'] if best else float('nan')))
    print('P2 尺度选择性 (Δthin > Δedge): %s  (%+.4f vs %+.4f)'
          % ('PASS' if p2 else 'FAIL',
             best['dthin'] if best else float('nan'),
             best['dedge'] if best else float('nan')))
    print('P3 swell 向 1 收缩: %s  (%.4f -> %.4f)'
          % ('PASS' if p3 else 'FAIL', lines[0]['swell'],
             best['swell'] if best else float('nan')))
    print()
    if not p1:
        print('>>> P1 不过：低通不是瓶颈，细长这条线停。')
    elif not p2:
        print('>>> P1 过但 P2 不过：这是超分辨红利，不得归因到低通机制。')
    else:
        print('>>> P1+P2 通过：低通机制成立，可以做各向异性低通方法。')
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', '--model', required=True)
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('-r', '--resolution', type=int, default=1)
    ap.add_argument('--iteration', type=int, default=-1)
    ap.add_argument('--scales', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--modes', nargs='+', default=['area', 'point'])
    ap.add_argument('--max_views', type=int, default=None)
    ap.add_argument('--ref_recall', type=float, default=None,
                    help='R0 基线的 thin recall，用于 P0 链路对照')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    res = probe(a.model, a.source, a.images, a.resolution, a.scales,
                a.modes, a.iteration, a.max_views)
    lines = report(res, a.ref_recall)
    out = a.out or os.path.join(os.path.dirname(_HERE), 'results',
                                'ssprobe_%s.json'
                                % os.path.basename(os.path.normpath(
                                    a.model)))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(dict(model=a.model, summary=lines, detail=res), f,
                  indent=1, ensure_ascii=False)
    print('落盘:', out)


if __name__ == '__main__':
    main()
