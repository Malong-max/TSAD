# -*- coding: utf-8 -*-
"""LAS 横向对比图生成：质量增益图 + 容量对比图。

只读 results/pair_stats.json（B1_las vs A2 的配对显著性分析）与
las_gaussians.json（两组高斯数），在本地用 matplotlib 出图，
**不需要 GPU、不渲染点云**。定性对比图（需要渲染）另见
render_compare.py，那个必须在 12GB 机器上跑。

产出（默认写入 figures/）：
  fig7_las_quality.png    四场景 × 三指标的 ΔPSNR/ΔSSIM/ΔLPIPS 柱状图
                          （带显著性星号与 95%CI 误差线）
  fig8_las_capacity.png   LAS vs TSAD 高斯数对比（双轴：数量 + 容量比）

风格与 make_paper_figures.py 保持一致：600 dpi、通栏 7.4 英寸、
A2/TSAD 用 #4E79A7、LAS 用 #E15759。

用法：
  python src/make_las_figures.py
  python src/make_las_figures.py --figdir figures --dpi 600
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# SIVP 要求：组合图 >= 600 dpi
DPI = 600
FIG_W = 7.4

# 与 make_paper_figures.py 同一套配色，保证论文内各图视觉一致
C_TSAD = '#4E79A7'      # 我们的方法（A2）
C_LAS = '#E15759'       # 对比基线（LAS）
C_GRID = '#DDDDDD'

SCENES = ['bicycle', 'truck', 'kitchen', 'garden']

# 论文里要报告的三个全局指标。键名对应 pair_stats.json 的 metrics 键。
# 四元组：(json键, 纵轴标签, 子图标题, 方向系数)。
# LPIPS 是 lower-better，原始 Δ(ours−base) 为负才代表改善，故乘 −1，
# 使三张子图统一为"向上 = TSAD 占优"；这一点必须在图注里写明。
METRICS = [
    ('psnr_all', 'PSNR improvement (dB)', '$\\Delta$PSNR', 1.0),
    ('ssim_all', 'SSIM improvement', '$\\Delta$SSIM', 1.0),
    ('lpips_all', 'LPIPS improvement', '$\\Delta$LPIPS (inverted)', -1.0),
]


def stars(p):
    """把 p 值转成星号，与论文图例约定一致：*** <0.001, ** <0.01, * <0.05"""
    if p is None:
        return ''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'n.s.'


def parse_wilcoxon_p(report):
    """从 report 字符串里抠出 wilcoxon 的 p 值。

    report 形如：'wilcoxon p=0.0000***  t p=0.0000  95%CI=[+0.1754,+0.3792]'
    只取 wilcoxon 的 p，因为 pooled 层面它是主检验（n=116）。
    """
    import re
    m = re.search(r'wilcoxon p=([0-9.]+)', report or '')
    return float(m.group(1)) if m else None


def parse_ci(report):
    """从 report 字符串里抠出 95%CI 的上下界，用于画误差线。

    返回 (lo, hi) 或 None。CI 是 Δ 的区间，可直接当不对称误差线用。
    """
    import re
    m = re.search(r'95%CI=\[([+-]?[0-9.]+),\s*([+-]?[0-9.]+)\]', report or '')
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def load(pair_json, gauss_json):
    """加载配对统计与高斯数。

    高斯数不在 pair_stats.json 里，必须从 las_gaussians.json 读；
    该文件由 collect_las_numbers.py 生成，或手工按实测值填写。
    """
    with open(pair_json, encoding='utf-8') as f:
        pair = json.load(f)
    gauss = {}
    if os.path.exists(gauss_json):
        with open(gauss_json, encoding='utf-8') as f:
            gauss = json.load(f)
    else:
        print('[警告] 缺 {}，fig8 容量图将跳过'.format(gauss_json))
    return pair, gauss


def fig_quality(pair, out_path, dpi):
    """四场景 × 三指标的 Δ 柱状图。

    柱高 = Δ（A2 − LAS），正数代表 TSAD 更好。LPIPS 已按"越大越好"
    取反，因此三张子图统一为"向上 = TSAD 占优"，读者不需要记住
    哪个指标方向相反 —— 这一点在图注里也要写明。
    """
    per_scene = {p['scene']: p for p in pair['per_scene']}

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 3.1))
    x = np.arange(len(SCENES))
    w = 0.62

    for ax, (key, ylabel, title, sign) in zip(axes, METRICS):
        vals, err_lo, err_hi, st = [], [], [], []
        for sc in SCENES:
            m = per_scene[sc]['metrics'].get(key)
            if m is None:
                vals.append(0.0); err_lo.append(0.0); err_hi.append(0.0)
                st.append(''); continue
            d = sign * m['delta']
            vals.append(d)
            ci = parse_ci(m['report'])
            if ci:
                # CI 是原始 Δ 的区间；乘 sign 后注意上下界要对调
                lo, hi = (sign * ci[0], sign * ci[1])
                if lo > hi:
                    lo, hi = hi, lo
                err_lo.append(d - lo)
                err_hi.append(hi - d)
            else:
                err_lo.append(0.0); err_hi.append(0.0)
            st.append(stars(parse_wilcoxon_p(m['report'])))

        vals = np.array(vals)
        bars = ax.bar(x, vals, w, color=C_TSAD, edgecolor='black',
                      linewidth=0.6, zorder=3)
        ax.errorbar(x, vals, yerr=[err_lo, err_hi], fmt='none',
                    ecolor='black', elinewidth=0.9, capsize=3, zorder=4)

        # 零线：读者判断"谁赢"的基准，必须画实
        ax.axhline(0, color='black', linewidth=0.9, zorder=2)
        ax.set_xticks(x)
        # 场景名写全。早期版本截成 4 个字符（bicy/truc/...），
        # 读者要猜缩写，且与 fig8 的全名写法不一致。
        ax.set_xticklabels(SCENES, fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(axis='y', color=C_GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

        # 显著性星号标在误差线上方
        top = vals + np.array(err_hi)
        span = (top.max() - vals.min()) or 1.0
        for xi, (v, s) in enumerate(zip(vals, st)):
            if not s:
                continue
            ax.text(xi, top[xi] + 0.06 * span, s, ha='center', va='bottom',
                    fontsize=8.5, fontweight='bold')

        # 留出星号空间
        ax.set_ylim(bottom=min(vals.min() - 0.15 * span, 0),
                    top=top.max() + 0.28 * span)
        ax.set_title(title, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print('[fig7] -> {}'.format(out_path))


def fig_capacity(gauss, out_path, dpi):
    """LAS vs TSAD 高斯数对比。

    左轴：两组的高斯数（成对柱），直接看绝对容量。
    右轴：LAS/TSAD 比值折线，一眼看出"LAS 在四个场景全部更省"。
    零线对齐：两轴都以 0 为底，避免双轴错位造成视觉误导
    （这个坑在 make_paper_figures.py 的 _align_zero 里踩过）。
    """
    las = [gauss[s]['las'] for s in SCENES]
    tsad = [gauss[s]['tsad'] for s in SCENES]
    ratio = [l / t for l, t in zip(las, tsad)]

    fig, ax1 = plt.subplots(figsize=(FIG_W * 0.62, 3.3))
    x = np.arange(len(SCENES))
    w = 0.36

    b1 = ax1.bar(x - w / 2, [v / 1e6 for v in las], w, label='LAS',
                 color=C_LAS, edgecolor='black', linewidth=0.6, zorder=3)
    b2 = ax1.bar(x + w / 2, [v / 1e6 for v in tsad], w, label='TSAD (ours)',
                 color=C_TSAD, edgecolor='black', linewidth=0.6, zorder=3)
    ax1.set_ylabel('Gaussians (millions)', fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(SCENES, fontsize=8.5)
    ax1.tick_params(axis='y', labelsize=8)
    ax1.grid(axis='y', color=C_GRID, linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_ylim(0, max(tsad) / 1e6 * 1.32)

    # 柱顶标数值，读者不用去猜刻度
    for bars, vals in ((b1, las), (b2, tsad)):
        for r, v in zip(bars, vals):
            ax1.text(r.get_x() + r.get_width() / 2, v / 1e6 + 0.04,
                     '{:.2f}'.format(v / 1e6), ha='center', va='bottom',
                     fontsize=7.5)

    # 右轴：容量比
    ax2 = ax1.twinx()
    ax2.plot(x, ratio, color='#333333', marker='D', markersize=5,
             linewidth=1.4, label='LAS / TSAD ratio', zorder=5)
    for xi, r in zip(x, ratio):
        ax2.annotate('{:.2f}x'.format(r), (xi, r), textcoords='offset points',
                     xytext=(0, 9), ha='center', fontsize=8)
    ax2.set_ylabel('LAS / TSAD capacity ratio', fontsize=9)
    ax2.tick_params(axis='y', labelsize=8)
    # 右轴从 0 起，与左轴同基线，避免双轴错位
    ax2.set_ylim(0, max(max(ratio) * 1.6, 1.0))
    ax2.axhline(1.0, color='#999999', linewidth=0.8, linestyle='--', zorder=1)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper left',
               framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print('[fig8] -> {}'.format(out_path))


def main():
    ap = argparse.ArgumentParser(description='LAS 横向对比图生成（不需 GPU）')
    ap.add_argument('--figdir', default=os.path.join(ROOT, 'figures'))
    ap.add_argument('--dpi', type=int, default=DPI)
    ap.add_argument('--pair', default=os.path.join(
        ROOT, 'results', 'pair_stats.json'))
    ap.add_argument('--gauss', default=os.path.join(
        ROOT, 'results', 'las_gaussians.json'))
    a = ap.parse_args()

    if not os.path.exists(a.pair):
        print('[错误] 缺 {}'.format(a.pair))
        return 1

    pair, gauss = load(a.pair, a.gauss)
    os.makedirs(a.figdir, exist_ok=True)

    fig_quality(pair, os.path.join(a.figdir, 'fig7_las_quality.png'), a.dpi)
    if gauss:
        missing = [s for s in SCENES if s not in gauss]
        if missing:
            print('[警告] las_gaussians.json 缺场景 {}，fig8 跳过'.format(missing))
        else:
            fig_capacity(gauss, os.path.join(a.figdir,
                                             'fig8_las_capacity.png'), a.dpi)
    return 0


if __name__ == '__main__':
    sys.exit(main())
