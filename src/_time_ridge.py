"""ridge_scalespace 单尺度内部分步计时 + 低风险优化的加速比验证。

thin_mask 单帧 100 s，是画像与 geo_thin/thin_perc 的唯一瓶颈。
优化必须逐像素等价，否则所有指标与上一轮不可比。
"""
import os
import sys
import time
import numpy as np
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import ridge_thin as RT  # noqa: E402


def timeit(fn, n=1):
    t = time.time()
    for _ in range(n):
        r = fn()
    return (time.time() - t) / n, r


def main():
    h, w = 1080, 1920
    rng = np.random.default_rng(0)
    gray = (rng.random((h, w)) * 255).astype(np.uint8)
    g = gray.astype(np.float32) / 255.0
    print('SIGMAS =', RT.SIGMAS, ' 共 %d 个尺度' % len(RT.SIGMAS))

    s = RT.SIGMAS[len(RT.SIGMAS) // 2]
    k = int(6 * s) | 1
    b = cv2.GaussianBlur(g, (k, k), s)

    t_blur, _ = timeit(lambda: cv2.GaussianBlur(g, (k, k), s), 3)
    print('GaussianBlur     %7.3f s' % t_blur)

    def sobels():
        gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
        gxx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
        gyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
        gxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3)
        return gx, gy, gxx, gyy, gxy
    t_sob, _ = timeit(sobels, 3)
    print('5x Sobel         %7.3f s' % t_sob)

    t_grid, (yy, xx) = timeit(
        lambda: np.mgrid[0:h, 0:w].astype(np.float32), 3)
    print('mgrid            %7.3f s   <- 每尺度都重建，可提到循环外' % t_grid)

    vx = np.full((h, w), 0.6, np.float32)
    vy = np.full((h, w), 0.8, np.float32)
    dd = 2.5 * s
    t_remap, _ = timeit(lambda: cv2.remap(
        b, xx + dd * vx, yy + dd * vy, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE), 3)
    print('1x remap         %7.3f s   (每尺度 2 次)' % t_remap)

    a1 = np.random.rand(h, w).astype(np.float32)
    a2 = np.random.rand(h, w).astype(np.float32)
    m = a1 > a2
    t_where, _ = timeit(lambda: np.where(m, a1, a2), 3)
    print('1x np.where      %7.3f s   (每尺度 6 次)' % t_where)
    t_inplace, _ = timeit(lambda: np.copyto(a2, a1, where=m), 3)
    print('1x copyto(where) %7.3f s   <- 就地，省一次全图分配' % t_inplace)

    print('-' * 52)
    per_scale = t_blur + t_sob + t_grid + 2 * t_remap + 6 * t_where
    print('单尺度合计       %7.3f s   x%d 尺度 = %.1f s/帧'
          % (per_scale, len(RT.SIGMAS), per_scale * len(RT.SIGMAS)))
    for nm, v in (('mgrid', t_grid), ('remap', 2 * t_remap),
                  ('where', 6 * t_where), ('sobel', t_sob),
                  ('blur', t_blur)):
        print('   %-6s %5.1f%%' % (nm, 100 * v / per_scale))

    t_real, _ = timeit(lambda: RT.ridge_scalespace(gray), 1)
    print('\n实测 ridge_scalespace %7.1f s（预估 %.1f s）'
          % (t_real, per_scale * len(RT.SIGMAS)))


if __name__ == '__main__':
    main()
