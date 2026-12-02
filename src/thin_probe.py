# -*- coding: utf-8 -*-
"""细长结构指标的**量程诊断**：在开始任何对比实验之前跑这个。

为什么必须有这一步：truck 上的 P1 判据（断裂率上升 > 0.03）从一开始就
不可能通过 —— R0 基线断裂率只有 0.007，32 个测试视角里 24 个恰好为 0。
指标的满量程和要求的变化量同一个数量级，这种判据无论方法对错都会 FAIL。
当时没先看基线分布，白跑了两个 30000 迭代的训练。

本脚本只看 GT 图像，不需要训练好的模型，所以抽完帧就能跑。
它回答两个问题：
  Q1 LSD 能检出多少细长线段？太少则这个场景做不了细长结构的立论。
  Q2 细长线段有多细、多长？和大物体直边分得开吗？

判定口径（写在这里，不许事后改）：
  合格场景 = 每视角细长线段数 >= 15，且细长/直边的宽度分布可分。
  这两条是"指标有量程"的必要条件，不是充分条件 —— 断裂率的量程要等
  R0 训完才知道，那一步用 geo_metrics.py。

用法：
  python src/thin_probe.py -s data/selfcap/zither_M_am --max_views 20
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MIN_SEGS_PER_VIEW = 15.0     # Q1 合格线


def main():
    import cv2
    from geo_metrics import detect_segs, split_thin_vs_edge

    ap = argparse.ArgumentParser(description='细长结构指标量程诊断')
    ap.add_argument('-s', '--source', required=True, help='场景目录')
    ap.add_argument('-i', '--images', default='images')
    ap.add_argument('--max_views', type=int, default=20)
    ap.add_argument('--min_len_ratio', type=float, default=0.04,
                    help='与 geo_metrics 保持一致，改了两边都要改')
    ap.add_argument('--scale', type=float, default=0.5,
                    help='缩放到训练分辨率的比例，-r 2 对应 0.5')
    ap.add_argument('--out', default=None,
                    help='报告落盘路径，默认 results/probe_<场景名>.txt')
    args = ap.parse_args()

    # 自己保证落盘：上一轮 Q1 判定只打了屏，窗口一关数就没了，
    # 而这个数决定场景能不能用，是后面所有指标的前提。
    _name = os.path.basename(args.source.rstrip('/\\')) or 'scene'
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _out = args.out or os.path.join(
        _root, 'results', 'probe_%s.txt' % _name)
    if os.path.dirname(_out):
        os.makedirs(os.path.dirname(_out), exist_ok=True)
    from selfcap_diag import Tee
    _tee = Tee(_out)
    sys.stdout = _tee
    import atexit

    def _fin():
        sys.stdout = _tee.stdout
        _tee.close()
        print('\n报告已写入 ->', _out)
    atexit.register(_fin)

    d = os.path.join(args.source, args.images)
    if not os.path.isdir(d):
        sys.exit('没有 %s' % d)
    files = sorted(f for f in os.listdir(d)
                   if f.lower().endswith(('.jpg', '.png')))
    if not files:
        sys.exit('%s 下没有图' % d)
    # 均匀取样，别只看视频开头
    idx = np.linspace(0, len(files) - 1, min(args.max_views, len(files)))
    files = [files[int(round(i))] for i in idx]

    n_thin, n_edge, thin_len, edge_len = [], [], [], []
    for f in files:
        im = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if args.scale != 1.0:
            im = cv2.resize(im, None, fx=args.scale, fy=args.scale,
                            interpolation=cv2.INTER_AREA)
        segs = detect_segs(im, args.min_len_ratio)
        thin, edge = split_thin_vs_edge(im, segs)
        n_thin.append(len(thin))
        n_edge.append(len(edge))
        for s in thin:
            thin_len.append(np.hypot(s[2] - s[0], s[3] - s[1]))
        for s in edge:
            edge_len.append(np.hypot(s[2] - s[0], s[3] - s[1]))

    if not n_thin:
        sys.exit('一张图都没读进来')
    nt, ne = np.array(n_thin, float), np.array(n_edge, float)
    h, w = im.shape[:2]

    print('=' * 64)
    print('场景 %s   评测尺寸 %dx%d   取样 %d 视角'
          % (os.path.basename(os.path.normpath(args.source)), w, h, len(nt)))
    print('=' * 64)
    print('细长线段/视角  均值 %.1f  中位 %.1f  最少 %d  最多 %d'
          % (nt.mean(), np.median(nt), nt.min(), nt.max()))
    print('直边线段/视角  均值 %.1f  中位 %.1f  最少 %d  最多 %d'
          % (ne.mean(), np.median(ne), ne.min(), ne.max()))
    print('零细长的视角   %d / %d' % (int((nt == 0).sum()), len(nt)))
    if thin_len:
        tl = np.array(thin_len)
        print('细长线段长度   中位 %.1f px  (占画面对角 %.1f%%)'
              % (np.median(tl), 100 * np.median(tl) / np.hypot(h, w)))
    if edge_len:
        el = np.array(edge_len)
        print('直边线段长度   中位 %.1f px' % np.median(el))

    print('-' * 64)
    ok = nt.mean() >= MIN_SEGS_PER_VIEW and (nt == 0).sum() == 0
    if ok:
        print('Q1 PASS：细长线段充足（均值 %.1f >= %.0f，无零视角）。'
              % (nt.mean(), MIN_SEGS_PER_VIEW))
        print('下一步：训 R0 基线，用 geo_metrics.py 看断裂率的量程，'
              '确认它不是常年为 0，再定 P1 阈值。')
    else:
        why = []
        if nt.mean() < MIN_SEGS_PER_VIEW:
            why.append('均值 %.1f < %.0f' % (nt.mean(), MIN_SEGS_PER_VIEW))
        if (nt == 0).sum():
            why.append('有 %d 个视角检不到细长线段' % int((nt == 0).sum()))
        print('Q1 FAIL：%s。' % '；'.join(why))
        print('这个场景撑不起细长结构的立论。换场景，不要降这条线 —— '
              'truck 就是在这一步被放过去的。')
    print('=' * 64)


if __name__ == '__main__':
    main()
