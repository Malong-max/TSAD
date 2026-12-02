"""区域 SSIM/LPIPS 对 1~2 px 结构有没有分辨力 —— 在合成目标上先验尺度。

为什么必须先做：_check_perc.py 里误差最大的 5% 像素上 LPIPS 反而更小，
提示它的空间 map 被深层感受野抹平了。LPIPS 的高层特征只有 1/16 分辨率，
上采样回来是块状，细线宽度比它的感受野小一两个数量级。若真分不开，
E1 对 lpips 的 "no" 必须归因为"指标分辨率不够"，不能读成"细长结构没问题"。
这是 LSD 检不出细线那次踩过的坑：检测器要先在合成目标上验证尺度。

受控合成，等 PSNR 对照（直接复现 thin_psnr 失效的机理）：
  参照   gt    = 灰底 + 5 条 2px 亮线（占比 2.0%，与入选场景 thin_pct 同量级）
  扰动A  线被完全擦掉       —— "细结构丢失"
  扰动B  整图均匀变暗 delta —— "整片轻微变暗"，delta 取使整图 MSE 与 A 相等
两者整图 PSNR 完全相同。一个对细结构有分辨力的指标，必须在线掩膜内
把 A 判得明显差于 B。分不开 => 该指标在这个尺度上没有量程。
"""
import os
import sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import thin_perc as TP  # noqa: E402

BG, AMP, W, N, SIZE = 60 / 255., 90 / 255., 2, 3, 256
# N=3 条 2px 线 => 占比 2.34%，与入选场景 thin_pct（>=1.6%）同量级。
# 占比是 W*N*SIZE/SIZE^2，不是 W*N/SIZE^2。


def build():
    gt = np.full((SIZE, SIZE), BG, np.float32)
    mask = np.zeros((SIZE, SIZE), bool)
    step = SIZE // (N + 1)
    for i in range(1, N + 1):
        x = i * step
        gt[:, x:x + W] = BG + AMP
        mask[:, x:x + W] = True
    frac = mask.mean()
    a = gt.copy()
    a[mask] = BG                      # 扰动A：擦掉线
    # float32 要显式保住：np.sqrt 返回 float64，相减会把整张图升成 double，
    # 之后 conv2d 与 float32 的高斯窗对不上类型
    delta = np.float32(AMP * np.sqrt(frac))
    b = np.clip(gt - delta, 0, 1).astype(np.float32)   # 扰动B：整片变暗
    return gt, a.astype(np.float32), b, mask, frac, float(delta)


def t3(x, dev):
    return torch.from_numpy(np.repeat(x[None], 3, 0)[None]).to(dev)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    gt, a, b, mask, frac, delta = build()
    print('合成: %dx%d  线宽 %dpx x %d 条  占比 %.2f%%  变暗量 %.4f (%.1f/255)'
          % (SIZE, SIZE, W, N, frac * 100, delta, delta * 255))
    G, A, B = t3(gt, dev), t3(a, dev), t3(b, dev)
    mse_a = float(((G - A) ** 2).mean()); mse_b = float(((G - B) ** 2).mean())
    print('整图 MSE  A=%.6e  B=%.6e  (比值 %.3f，应为 1.000)'
          % (mse_a, mse_b, mse_b / mse_a))
    print('整图 PSNR A=%.3f  B=%.3f dB' % (10 * np.log10(1 / mse_a),
                                           10 * np.log10(1 / mse_b)))

    lp = TP.SpatialLPIPS('vgg', dev)
    mt = torch.from_numpy(TP.dilate(mask, 2.0)).to(dev)
    print('\n%-8s %12s %12s %12s %10s' % ('量', 'A 线丢失', 'B 整片变暗',
                                          'A-B', '分得开'))
    rows = []
    for name, pred in (('A', A), ('B', B)):
        sm = TP.ssim_map(G, pred)
        lm = lp.maps(G, pred)
        rows.append(dict(
            ssim=TP.region_mean(sm, mt), lpips=TP.region_mean(lm, mt),
            psnr=TP.region_psnr_t(G, pred, mt),
            ssim_full=float(sm.mean()), lpips_full=float(lm.mean())))
    for k, better_small in (('psnr', False), ('ssim', False), ('lpips', True)):
        va, vb = rows[0][k], rows[1][k]
        worse = (va > vb) if better_small else (va < vb)
        rel = abs(va - vb) / max(abs(vb), 1e-9)
        print('%-8s %12.5f %12.5f %12.5f %10s'
              % ('区域' + k, va, vb, va - vb,
                 'YES %.0f%%' % (rel * 100) if worse and rel > 0.05
                 else 'no'))
    print('\n%-8s %12.5f %12.5f' % ('全图ssim', rows[0]['ssim_full'],
                                    rows[1]['ssim_full']))
    print('%-8s %12.5f %12.5f' % ('全图lpips', rows[0]['lpips_full'],
                                  rows[1]['lpips_full']))


if __name__ == '__main__':
    main()
