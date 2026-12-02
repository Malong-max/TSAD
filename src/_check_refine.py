"""refine_thin 加速版必须与参照实现逐位相同，否则所有指标与上一轮不可比。

用真实帧测，不用随机噪声：噪声图的连通域又小又碎，覆盖不到
"大而细长的域"那条分支，而真实场景正是靠那条分支留下线结构。
"""
import os
import sys
import time
import numpy as np
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import ridge_thin as RT  # noqa: E402

ROOT = os.path.dirname(_HERE)


def frames():
    """找几张真实图：m360/bicycle 原图 + 一张合成细线图。"""
    out = []
    d = os.path.join(ROOT, 'data', 'm360', 'bicycle', 'images_4')
    if os.path.isdir(d):
        for f in sorted(os.listdir(d))[:2]:
            im = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                out.append((f, im))
    syn = np.full((400, 600), 60, np.uint8)
    for i in range(1, 6):
        syn[:, i * 100:i * 100 + 2] = 150
    syn[200:202, :] = 150
    out.append(('synthetic_lines', syn))
    return out


def main():
    k_sigma, _ = RT.calibrate()
    print('k_sigma = %.4f' % k_sigma)
    allsame = True
    for name, gray in frames():
        r = RT.ridge_scalespace(gray)
        width_px = r['width_sigma'] * k_sigma
        raw = (r['ridgeness'] > RT.MIN_RIDGENESS) & (width_px <= 6.0)
        n_cc = cv2.connectedComponentsWithStats(
            raw.astype(np.uint8), connectivity=8)[0]

        t = time.time()
        fast = RT.refine_thin(raw)
        t_fast = time.time() - t
        t = time.time()
        ref = RT._refine_thin_ref(raw)
        t_ref = time.time() - t

        same = bool(np.array_equal(fast, ref))
        allsame &= same
        print('%-18s %s  连通域 %6d  原始脊 %7d px  '
              'fast %6.2fs  ref %7.2fs  加速 %5.1fx  %s'
              % (name, gray.shape, n_cc, int(raw.sum()), t_fast, t_ref,
                 t_ref / max(t_fast, 1e-9),
                 'IDENTICAL' if same else 'DIFF !!'))
        if not same:
            d = fast != ref
            print('   不一致像素 %d 个' % int(d.sum()))
    print('\n结论:', 'PASS 逐位等价' if allsame else 'FAIL 不可用')


if __name__ == '__main__':
    main()
