"""ridge_profile 先在宽度已知的合成线上验尺度，再拿它解释真实数据。

三件事必须对：
  1 已知 2px 线，fwhm 要量到 2 附近（不是 0 也不是 6）
  2 模糊后 fwhm 变大、amp 变小，且方向稳定 —— 这是 E3 要报的两个量
  3 暗脊与亮脊对称：把图反相，两个量应基本不变（符号翻转写错就会露出来）
"""
import os
import sys
import numpy as np
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import ridge_thin as RT  # noqa: E402
import ridge_profile as RP  # noqa: E402

BG, AMP = 60, 90


def make(width, invert=False):
    img = np.full((240, 360), BG, np.uint8)
    for i in range(1, 5):
        x = i * 72
        img[:, x:x + width] = BG + AMP
    if invert:
        img = 255 - img
    return img


def run(width, blur, invert):
    gt = make(width, invert)
    rd = gt if blur <= 0 else cv2.GaussianBlur(
        gt, (int(6 * blur) | 1, int(6 * blur) | 1), blur)
    k_sigma, _ = RT.calibrate()
    mask, _, r = RT.thin_mask(gt, k_sigma, max_width=6.0)
    if not mask.any():
        return None
    m = RP.measure(gt.astype(np.float32) / 255., rd.astype(np.float32) / 255.,
                   mask, r)
    if m is None:
        return None
    med = lambda a: float(np.median(a))  # noqa: E731
    return dict(n=m['n'], amp_gt=med(m['amp_gt']), amp_rd=med(m['amp_rd']),
                fwhm_gt=med(m['fwhm_gt']), fwhm_rd=med(m['fwhm_rd']),
                keep=med(m['amp_rd']) / max(med(m['amp_gt']), 1e-9),
                swell=med(m['fwhm_rd']) / max(med(m['fwhm_gt']), 1e-9))


def main():
    print('%-22s %6s %8s %8s %8s %8s %8s %8s'
          % ('设置', '点数', 'amp_gt', 'amp_rd', 'fwhm_gt', 'fwhm_rd',
             '对比保留', '宽度膨胀'))
    rows = {}
    for width in (2, 3, 5):
        for blur in (0.0, 1.0, 2.0):
            for invert in (False, True):
                tag = '%dpx blur=%.0f%s' % (width, blur,
                                            ' 暗脊' if invert else '')
                v = run(width, blur, invert)
                if v is None:
                    print('%-22s  检不出' % tag)
                    continue
                rows[tag] = v
                print('%-22s %6d %8.4f %8.4f %8.2f %8.2f %8.3f %8.3f'
                      % (tag, v['n'], v['amp_gt'], v['amp_rd'],
                         v['fwhm_gt'], v['fwhm_rd'], v['keep'], v['swell']))

    print('\n检查')
    a = rows.get('2px blur=0'); b = rows.get('2px blur=2')
    if a:
        ok = 1.5 <= a['fwhm_gt'] <= 3.0
        print('  1 已知 2px 线 fwhm_gt=%.2f  %s'
              % (a['fwhm_gt'], 'PASS' if ok else 'FAIL 尺度不对'))
    if a and b:
        print('  2 模糊 sigma=2 后 对比保留 %.3f 宽度膨胀 %.3f  %s'
              % (b['keep'], b['swell'],
                 'PASS' if b['keep'] < 0.9 and b['swell'] > 1.1
                 else 'FAIL 方向不对'))
    for w in (2, 3, 5):
        x, y = rows.get('%dpx blur=1' % w), rows.get('%dpx blur=1 暗脊' % w)
        if x and y:
            d = abs(x['keep'] - y['keep'])
            print('  3 %dpx 亮/暗脊 对比保留 %.3f vs %.3f  差 %.3f  %s'
                  % (w, x['keep'], y['keep'], d,
                     'PASS' if d < 0.05 else 'FAIL 符号处理有问题'))


if __name__ == '__main__':
    main()
