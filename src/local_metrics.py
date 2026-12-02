"""本地复算 PSNR/SSIM/LPIPS，公式与官方 gaussian-splatting/metrics.py 逐行对齐。

为什么要这个脚本：ad_g05 是在 12GB 机器上训的，只拷回了 test 渲染图，没有
results.json。判据（>0.15 dB 且三指标同向）必须有这三个数才能判。

对齐方式（不 import 官方 loss_utils，因为它顶部会 import fused_ssim 编译扩展，
本机没装会直接失败）：
  PSNR  = 20*log10(1/sqrt(mse))，mse 在整图(C*H*W)上取均值 —— utils/image_utils.py
  SSIM  = 11x11 高斯窗 sigma=1.5，C1=0.01^2 C2=0.03^2，padding=5，groups=3，
          ssim_map.mean() —— utils/loss_utils.py
  LPIPS = lpipsPyTorch 的 vgg（官方 metrics.py 用 net_type='vgg'）

自检：拿 po_on_r0.5b 复算，必须对上官方落盘的 21.690718 / 0.740507 / 0.191300。
对不上就说明公式或读图有偏差，此时 ad_g05 的数一律不准用。
"""
import argparse
import json
import os
from math import exp

import torch
import torch.nn.functional as F
from PIL import Image

REPO = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'gaussian-splatting')


def to_tensor(path):
    """等价于 torchvision.transforms.functional.to_tensor：HWC uint8 -> 1,3,H,W in [0,1]"""
    import numpy as np
    a = np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8)
    # .contiguous() 必须有：permute 后非连续，官方 to_tensor 返回连续张量，
    # 且 psnr 里的 .view() 对非连续张量会直接报错
    t = torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous().float().div(255.0)
    return t.unsqueeze(0)


def psnr(img1, img2):
    mse = ((img1 - img2) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return (20 * torch.log10(1.0 / torch.sqrt(mse))).mean()


def _window(window_size, channel):
    g = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * 1.5 ** 2))
                      for x in range(window_size)])
    g = (g / g.sum()).unsqueeze(1)
    w2 = g.mm(g.t()).float().unsqueeze(0).unsqueeze(0)
    return w2.expand(channel, 1, window_size, window_size).contiguous()


def ssim(img1, img2, window_size=11):
    ch = img1.size(-3)
    w = _window(window_size, ch).to(img1.device).type_as(img1)
    pad = window_size // 2
    mu1 = F.conv2d(img1, w, padding=pad, groups=ch)
    mu2 = F.conv2d(img2, w, padding=pad, groups=ch)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    s1 = F.conv2d(img1 * img1, w, padding=pad, groups=ch) - mu1_sq
    s2 = F.conv2d(img2 * img2, w, padding=pad, groups=ch) - mu2_sq
    s12 = F.conv2d(img1 * img2, w, padding=pad, groups=ch) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu1_mu2 + C1) * (2 * s12 + C2)) / \
        ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return m.mean()


def get_lpips(device):
    """返回 criterion 或 None。权重需联网下载 vgg16，失败就跳过 LPIPS。"""
    import sys
    sys.path.insert(0, REPO)
    try:
        from lpipsPyTorch.modules.lpips import LPIPS
        return LPIPS('vgg', '0.1').to(device).eval()
    except Exception as e:
        print('[LPIPS] 不可用，跳过：{}: {}'.format(type(e).__name__, e))
        return None


def eval_dir(model_dir, method='ours_30000', device='cpu', crit=None):
    """按 renders/ 里的文件名逐张配对 gt/，返回汇总与逐图结果。"""
    md = os.path.join(model_dir, 'test', method)
    rd, gd = os.path.join(md, 'renders'), os.path.join(md, 'gt')
    names = sorted(os.listdir(rd))
    per = {}
    ps, ss, lp = [], [], []
    for n in names:
        r = to_tensor(os.path.join(rd, n)).to(device)
        g = to_tensor(os.path.join(gd, n)).to(device)
        p_, s_ = float(psnr(r, g)), float(ssim(r, g))
        ps.append(p_)
        ss.append(s_)
        rec = dict(PSNR=p_, SSIM=s_)
        if crit is not None:
            with torch.no_grad():
                # LPIPS 约定输入 [-1,1]，lpipsPyTorch 内部已做归一化，按官方原样传 [0,1]
                l_ = float(crit(r, g))
            lp.append(l_)
            rec['LPIPS'] = l_
        per[n] = rec
    out = dict(n=len(names),
               PSNR=sum(ps) / len(ps), SSIM=sum(ss) / len(ss))
    if lp:
        out['LPIPS'] = sum(lp) / len(lp)
    return out, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', '--model_paths', nargs='+', required=True)
    ap.add_argument('--method', default='ours_30000')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--no_lpips', action='store_true')
    ap.add_argument('--out', default=None, help='汇总落盘 json')
    ap.add_argument('--write_results', action='store_true',
                    help='给缺 results.json 的目录补写一份（不覆盖已存在的）')
    cfg = ap.parse_args()

    crit = None if cfg.no_lpips else get_lpips(cfg.device)
    allres = {}
    for m in cfg.model_paths:
        s, per = eval_dir(m, cfg.method, cfg.device, crit)
        name = os.path.basename(os.path.normpath(m))
        allres[name] = s
        print('[{}] n={} PSNR={:.6f} SSIM={:.6f} LPIPS={}'.format(
            name, s['n'], s['PSNR'], s['SSIM'],
            '{:.6f}'.format(s['LPIPS']) if 'LPIPS' in s else '—'))
        rj = os.path.join(m, 'results.json')
        if os.path.exists(rj):
            off = json.load(open(rj, encoding='utf-8'))[cfg.method]
            d = s['PSNR'] - off['PSNR']
            print('    官方落盘 PSNR={:.6f} SSIM={:.6f} LPIPS={:.6f} | 复算差值 '
                  'dPSNR={:+.2e} dSSIM={:+.2e}'.format(
                      off['PSNR'], off['SSIM'], off['LPIPS'], d,
                      s['SSIM'] - off['SSIM']))
            if 'LPIPS' in s:
                print('    dLPIPS={:+.2e}'.format(s['LPIPS'] - off['LPIPS']))
            allres[name]['official'] = off
        elif cfg.write_results:
            payload = {cfg.method: {k: s[k] for k in ('SSIM', 'PSNR', 'LPIPS')
                                    if k in s}}
            payload[cfg.method]['_source'] = 'src/local_metrics.py 本地复算'
            with open(rj, 'w', encoding='utf-8') as f:
                json.dump(payload, f, indent=1, ensure_ascii=False)
            print('    已补写', rj)
        per_p = os.path.join(m, 'per_view_local.json')
        with open(per_p, 'w', encoding='utf-8') as f:
            json.dump(per, f, indent=1, ensure_ascii=False)
    if cfg.out:
        with open(cfg.out, 'w', encoding='utf-8') as f:
            json.dump(allres, f, indent=2, ensure_ascii=False)
        print('已写出', cfg.out)


if __name__ == '__main__':
    main()
