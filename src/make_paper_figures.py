# -*- coding: utf-8 -*-
"""论文核心图表生成：预算-质量效率图 + 组件消融图。

只读 results/tables/results_flat.csv 与 results/diagnose_a0a6.json，
在本地用 matplotlib 出图，不需要 GPU、不依赖 open3d。

产出（默认写入 figures/）：
  fig2_budget_quality.png   预算增量 vs PSNR 增益散点（A2 落在左上=省预算高收益）
  fig3_ablation.png         组件消融柱状图（ΔPSNR + 预算增量，A1 负贡献可见）

用法：
  python src/make_paper_figures.py
  python src/make_paper_figures.py --figdir figures --scenes bicycle truck kitchen garden
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLOR = {
    'A0': '#888888', 'A1': '#E15759', 'A2': '#4E79A7', 'A3': '#F28E2B',
    'A4': '#B07AA1', 'A5': '#59A14F', 'A6': '#76B7B2',
}
MARKER = {
    'A1': 'v', 'A2': 'o', 'A3': 's', 'A4': 'X', 'A5': '^', 'A6': 'D',
}
NAME = {
    'A0': '3DGS baseline',
    'A1': 'per-Gauss thresh only',
    'A2': 'thin-aware only (ours)',
    'A3': 'full + breaker',
    'A4': 'global thresh (both)',
    'A5': 'full, no breaker',
    'A6': 'budget-matched baseline',
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# SIVP 要求：组合图 >=600 dpi，半色调 >=300 dpi。此处按最高要求真渲染。
DPI = 600
# Springer 双栏排版单栏约 3.4 英寸、通栏约 7.5 英寸。画布按通栏上限设定，
# 避免排版时被缩放导致字号变小。
FIG_W = 7.4


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load(csv_path, diag_path):
    rows = list(csv.DictReader(open(csv_path, encoding='utf-8')))
    diag = {}
    if os.path.exists(diag_path):
        for d in json.load(open(diag_path, encoding='utf-8')):
            diag[d['name']] = d
    # A0 基线高斯数只存在于 diagnose（CSV 里基线不写 thin_log）
    a0n, a6n = {}, {}
    for k, v in diag.items():
        n = v.get('n_gaussians')
        if not n:
            continue
        sc = k.split('_', 1)[1]
        if k.startswith('A0_'):
            a0n[sc] = int(n)
        elif k.startswith('A6_'):
            a6n[sc] = int(n)
    return rows, a0n, a6n, diag


def cell(rows, sc, v, field):
    for r in rows:
        if r['scene'] == sc and r['variant'] == v:
            return f(r.get(field))
    return None


def n_gauss(rows, a0n, a6n, sc, v):
    if v == 'A0':
        return a0n.get(sc)
    if v == 'A6':
        # A6 高斯数：优先 diagnose，其次 CSV
        return a6n.get(sc) or cell(rows, sc, 'A6', 'n_gaussians')
    return cell(rows, sc, v, 'n_gaussians')


def psnr_of(rows, diag, sc, v):
    """全局 PSNR：优先 CSV；A6 不在 collect_results 的 VARIANTS 里，
    CSV 没有它的行，回退到 diagnose 的 eval_masked.psnr_all。"""
    p = cell(rows, sc, v, 'psnr_all')
    if p is None and v == 'A6':
        d = diag.get('A6_%s' % sc)
        if d:
            p = d.get('eval_masked', {}).get('psnr_all')
    return p


def fig_budget_quality(rows, a0n, a6n, diag, scenes, out):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 0.62))
    plotted = {}
    for sc in scenes:
        a0 = a0n.get(sc)
        if not a0:
            continue
        for v in ['A1', 'A2', 'A3', 'A4', 'A5', 'A6']:
            n = n_gauss(rows, a0n, a6n, sc, v)
            p_v = psnr_of(rows, diag, sc, v)
            p_a0 = cell(rows, sc, 'A0', 'psnr_all')
            if not n or p_v is None or p_a0 is None:
                continue
            xb = 100.0 * (n / a0 - 1.0)
            dp = p_v - p_a0
            ax.scatter(xb, dp, s=70, c=COLOR[v], marker=MARKER[v],
                       edgecolors='k', linewidths=0.5, zorder=3)
            plotted.setdefault(v, []).append((sc, xb, dp))
    ax.axhline(0, color='#cccccc', lw=1, zorder=1)
    ax.axvline(0, color='#cccccc', lw=1, zorder=1)
    handles = [plt.Line2D([0], [0], marker=MARKER[v], color='none',
                          markerfacecolor=COLOR[v], markeredgecolor='k',
                          markersize=9, label='%s  %s' % (v, NAME[v]))
               for v in ['A2', 'A5', 'A3', 'A6', 'A1', 'A4'] if v in plotted]
    # 图例放图外下方，避免遮挡右上角密集的数据点
    ax.legend(handles=handles, fontsize=8, loc='upper center',
              bbox_to_anchor=(0.5, -0.13), ncol=3, framealpha=0.9)
    ax.set_xlabel('Extra Gaussians over baseline (%)', fontsize=11)
    ax.set_ylabel(r'$\Delta$PSNR vs. baseline (dB)', fontsize=11)
    ax.set_title('Budget vs. Quality: thin-aware (A2) dominates', fontsize=12)
    if 'A2' in plotted:
        xs = [p[1] for p in plotted['A2']]
        ys = [p[2] for p in plotted['A2']]
        ax.annotate('A2: best gain\nat lowest budget',
                    xy=(float(np.mean(xs)), float(np.mean(ys)) - 0.03),
                    xytext=(6, -0.42),
                    fontsize=9, color=COLOR['A2'],
                    arrowprops=dict(arrowstyle='->', color=COLOR['A2'], lw=1.2))
    ax.grid(alpha=0.25, ls=':')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print('  -> %s (dpi=%d)' % (out, DPI))


def _align_zero(ax, ax2, lo, hi, lo2, hi2):
    """让主轴与副轴的 y=0 落在同一高度：按主轴零点的相对位置换算副轴范围。"""
    pad = 0.12
    lo, hi = lo - pad * (hi - lo), hi + pad * (hi - lo)
    lo2, hi2 = lo2 - pad * (hi2 - lo2), hi2 + pad * (hi2 - lo2)
    r = (0.0 - lo) / (hi - lo)          # 主轴零点自底向上的比例
    r = min(max(r, 0.05), 0.95)
    scale = max(hi2 / (1 - r), -lo2 / r) if r not in (0, 1) else max(hi2, -lo2)
    ax.set_ylim(lo, hi)
    ax2.set_ylim(-r * scale, (1 - r) * scale)


def fig_ablation(rows, a0n, scenes, out):
    use = [s for s in ['bicycle', 'truck'] if s in scenes and s in a0n]
    if not use:
        print('  [跳过] 消融图需要 bicycle/truck 的基线高斯数')
        return
    variants = ['A1', 'A2', 'A3', 'A4', 'A5']
    # 画布宽度封顶到期刊通栏 FIG_W，按面板数均分，避免排版时被缩放
    w = min(FIG_W, 5.5 * len(use))
    fig, axes = plt.subplots(1, len(use), figsize=(w, w * 0.62),
                             squeeze=False)
    axes = axes[0]
    for ax, sc in zip(axes, use):
        a0 = a0n[sc]
        dp, bud, labs = [], [], []
        for v in variants:
            p_v = cell(rows, sc, v, 'psnr_all')
            p_a0 = cell(rows, sc, 'A0', 'psnr_all')
            n = n_gauss(rows, a0n, {}, sc, v)
            if p_v is None or p_a0 is None:
                continue
            dp.append(p_v - p_a0)
            bud.append(100 * (n / a0 - 1) if n else 0)
            labs.append(v)
        x = np.arange(len(labs))
        ax.bar(x - 0.2, dp, 0.4, label=r'$\Delta$PSNR (dB)',
               color=[COLOR[v] for v in labs], edgecolor='k', linewidth=0.5)
        ax2 = ax.twinx()
        ax2.bar(x + 0.2, bud, 0.4, label='budget +%', color='#dddddd',
                edgecolor='#999999', linewidth=0.5, hatch='//')
        ax.axhline(0, color='#333333', lw=0.8)
        _align_zero(ax, ax2, min(dp + [0.0]), max(dp + [0.0]),
                    min(bud + [0.0]), max(bud + [0.0]))
        ax.set_xticks(x)
        ax.set_xticklabels([v for v in labs], fontsize=9)
        ax.set_ylabel(r'$\Delta$PSNR (dB)', fontsize=10)
        ax2.set_ylabel('Extra Gaussians (%)', fontsize=10, color='#666666')
        ax.set_title('%s  (baseline = %s)' % (sc, format(a0, ',')), fontsize=11)
        ax.set_xlabel('Ablation variant', fontsize=10)
        off = 0.025 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        for xi, d in zip(x - 0.2, dp):
            ax.text(xi, d + (off if d >= 0 else -off), '%+.3f' % d,
                    ha='center', va='bottom' if d >= 0 else 'top', fontsize=7.5)
    fig.suptitle('Component Ablation: thin-aware (A2) is the effective part; '
                 'per-Gauss threshold (A1) is not', fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print('  -> %s (dpi=%d)' % (out, DPI))


def main():
    ap = argparse.ArgumentParser(description='生成论文核心图表')
    ap.add_argument('--csv', default=os.path.join(
        ROOT, 'results', 'tables', 'results_flat.csv'))
    ap.add_argument('--diag', default=os.path.join(
        ROOT, 'results', 'diagnose_a0a6.json'))
    ap.add_argument('--figdir', default=os.path.join(ROOT, 'figures'))
    ap.add_argument('--scenes', nargs='*',
                    default=['bicycle', 'truck', 'kitchen', 'garden'])
    ap.add_argument('--dpi', type=int, default=600,
                    help='渲染分辨率；SIVP 要求组合图>=600、半色调>=300')
    a = ap.parse_args()
    if not os.path.exists(a.csv):
        sys.exit('找不到 CSV: %s' % a.csv)
    global DPI
    DPI = a.dpi
    os.makedirs(a.figdir, exist_ok=True)
    rows, a0n, a6n, diag = load(a.csv, a.diag)
    print('A0 基线高斯数:', a0n)
    print('A6 预算高斯数:', a6n)
    print()
    print('=== Fig 2  预算-质量散点 ===')
    fig_budget_quality(rows, a0n, a6n, diag, a.scenes,
                       os.path.join(a.figdir, 'fig2_budget_quality.png'))
    print('=== Fig 3  组件消融 ===')
    fig_ablation(rows, a0n, a.scenes,
                 os.path.join(a.figdir, 'fig3_ablation.png'))


if __name__ == '__main__':
    main()
