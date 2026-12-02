"""前提验证：补齐测试时位姿对齐后，方法间的相对排名是否变化？

判据 2026-09-25 跑前写死（report/data.py CRIT）：
  C1 三个方法与对照组的排序出现任意一对翻转
  C2 base 与对照组的缺口变化超过 0.3 dB
满足任一条 → "协议影响结论"成立，评测协议基准方向可做；
两条都不满足 → 降级为论文一节，转条码方向。

== 为什么是图像空间对齐，而不是真的 se3 优化 ==
BARF 的 evaluate_test_time_photometric_optim 对每个测试视角优化一个 se3 参数，
每次迭代都要重新渲染。本地三组输出**只有渲染图、没有 point_cloud.ply**
（12GB 机器没拷回），所以无法重渲染，真 se3 优化在本地做不了。

替代：在图像空间做光度对齐（cv2.findTransformECC），它与 se3 优化的关系是——
小位姿扰动下，单个视角的像素位移可用 2D 参数化运动近似：
  translation  ~ 纯平移分量（第五节暴力整像素搜索的亚像素版）
  affine       ~ 加上小旋转、尺度（光轴方向误差、前后平移）
  homography   ~ 加上平面透视（主平面近似下的完整小 se3）
**近似不了的是视差**：位姿变化引起的遮挡和深度相关位移不是全局 2D 变换。
所以本脚本给出的是比暴力搜索更紧的**下界**，仍然低估真 se3 优化。
这对判据是安全方向：下界都能让排名翻转，真优化只会更明显。

== 公平性 ==
- 三组用完全相同的对齐流程与超参，不给任何一组特殊待遇
- 统一裁掉 crop=40 像素边框，且 before/after 用同一裁剪，
  避免"把难算的边缘裁掉"造出假改善
- 对齐只动渲染图，不动 gt；不使用任何测试集统计量去调参
"""

import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

CROP = 40
GT_MODEL = 'pose_s0_r0'      # 干净位姿组的 gt 即真值（三组 gt 已验证哈希一致）
MODELS = ['pose_s0_r0', 'po_on_r0.5b', 'ad_g05']
LABEL = {'pose_s0_r0': 'base(干净位姿)',
         'po_on_r0.5b': 'ctrl(联合优化)',
         'ad_g05': 'g05(自适应致密化)'}


def load(model, kind, view, root='output', method='ours_30000'):
    p = os.path.join(root, model, 'test', method, kind, view)
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float64) / 255.0


def views(model='pose_s0_r0', root='output', method='ours_30000'):
    d = os.path.join(root, model, 'test', method, 'renders')
    return sorted(os.listdir(d))


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 1e9 if mse <= 0 else 20.0 * np.log10(1.0 / np.sqrt(mse))


def crop_c(x, c=CROP):
    return x[c:-c, c:-c]


def gray(x):
    return cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2GRAY)


WARP = {'translation': cv2.MOTION_TRANSLATION,
        'euclidean': cv2.MOTION_EUCLIDEAN,
        'affine': cv2.MOTION_AFFINE,
        'homography': cv2.MOTION_HOMOGRAPHY}


def ecc_align(gt, r, mode='affine', iters=200, eps=1e-6):
    """用 ECC 把渲染图对齐到 gt。返回对齐后的图和是否成功。

    ECC = 增强相关系数，对光照线性变化不变，这里正好合适：
    我们要找的是几何错位，不希望把亮度差异也吸收进去。
    在 gray 上估变换（3 通道分别估会给出不一致的几何，物理上不对），
    再把同一个变换应用到 3 个通道。
    """
    wm = WARP[mode]
    n = 3 if wm == cv2.MOTION_HOMOGRAPHY else 2
    W = np.eye(3, dtype=np.float32)[:n]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
    try:
        _, W = cv2.findTransformECC(gray(gt), gray(r), W, wm, crit, None, 5)
    except cv2.error:
        return r, False        # 不收敛就退回原图，绝不抛掉这个视角
    h, w = r.shape[:2]
    f = cv2.warpPerspective if wm == cv2.MOTION_HOMOGRAPHY else cv2.warpAffine
    # BORDER_REFLECT：对齐会把边界外的像素移进来，用反射填充比补零干净；
    # 反正统一裁掉 crop 像素边框，填充策略影响不到评测区域
    out = f(r.astype(np.float32), W, (w, h),
            flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT)
    return np.clip(out.astype(np.float64), 0.0, 1.0), True


def shift_of(W_like, gt, r, aligned, c):
    """用对齐前后的像素位移量刻画伪影大小（与第五节的 shift 口径一致）"""
    d = aligned - r
    return float(np.mean(np.abs(d)))


def run_align(models=MODELS, mode='affine', crop=CROP):
    vs = views()
    rows = {}
    for m in models:
        per = []
        nfail = 0
        for v in vs:
            gt = load(GT_MODEL, 'gt', v)
            r = load(m, 'renders', v)
            al, ok = ecc_align(gt, r, mode)
            if not ok:
                nfail += 1
            p0 = psnr(crop_c(r, crop), crop_c(gt, crop))
            p1 = psnr(crop_c(al, crop), crop_c(gt, crop))
            per.append(dict(view=v, before=p0, after=p1, gain=p1 - p0, ok=ok))
        b = float(np.mean([x['before'] for x in per]))
        a = float(np.mean([x['after'] for x in per]))
        rows[m] = dict(label=LABEL[m], before=b, after=a, gain=a - b,
                       n_fail=nfail, per_view=per)
        print('  {:<24} {:.4f} -> {:.4f}  ({:+.4f})  fail={}'.format(
            LABEL[m], b, a, a - b, nfail))
    return rows


def judge(rows, ctrl='po_on_r0.5b', base='pose_s0_r0'):
    """按跑前写死的判据评估。C1 排名翻转，C2 缺口变化 > 0.3 dB。"""
    ms = [m for m in rows if m != base]
    # C1：把对照组当基准，看每个方法相对它的符号是否翻转
    flips = []
    for m in ms:
        if m == ctrl:
            continue
        d0 = rows[m]['before'] - rows[ctrl]['before']
        d1 = rows[m]['after'] - rows[ctrl]['after']
        if np.sign(d0) != np.sign(d1):
            flips.append(dict(method=m, d_before=d0, d_after=d1))
    # C2：base 与对照组的缺口
    g0 = rows[base]['before'] - rows[ctrl]['before']
    g1 = rows[base]['after'] - rows[ctrl]['after']
    c2 = abs(g1 - g0)
    return dict(c1_flips=flips, c1_pass=len(flips) > 0,
                gap_before=g0, gap_after=g1, gap_change=c2,
                c2_pass=c2 > 0.3,
                passed=len(flips) > 0 or c2 > 0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crop', type=int, default=CROP)
    ap.add_argument('--out', default='results/protocol_align.json')
    ap.add_argument('--modes', default='translation,affine,homography')
    a = ap.parse_args()

    res = {}
    for mode in a.modes.split(','):
        print('[{}]'.format(mode))
        rows = run_align(mode=mode, crop=a.crop)
        j = judge(rows)
        print('  判据: C1排名翻转={} C2缺口变化={:.4f}dB({}) -> {}'.format(
            j['c1_pass'], j['gap_change'], j['c2_pass'],
            '通过' if j['passed'] else '不通过'))
        res[mode] = dict(rows=rows, judge=j)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(dict(crop=a.crop, gt_model=GT_MODEL, result=res), f,
                  ensure_ascii=False, indent=1)
    print('已写出', a.out)


if __name__ == '__main__':
    main()
