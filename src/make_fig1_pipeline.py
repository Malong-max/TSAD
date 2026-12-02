# -*- coding: utf-8 -*-
r"""Fig. 1 方法流程示意图。

按 src/thin_combined.py 与 src/thin_struct.py 的实际实现绘制，参数默认值取自
代码而非记忆：thin_ratio=3.0, frac_cap=0.15, keep_short=True。

用法：
  python src\make_fig1_pipeline.py
  python src\make_fig1_pipeline.py --dpi 600 --out figures\fig1.png
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

C_BOX = '#4E79A7'
C_DEC = '#F28E2B'
C_OUT = '#59A14F'
C_GREY = '#888888'
C_TEXT = '#1a1a1a'


def box(ax, x, y, w, h, text, fc, fs=9.0, bold=False, ec=None):
    """画一个圆角矩形节点并居中写字。"""
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle='round,pad=0.012,rounding_size=0.05',
                       linewidth=1.4, edgecolor=ec or fc, facecolor=fc,
                       alpha=0.16, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, color=C_TEXT, zorder=3,
            fontweight='bold' if bold else 'normal', linespacing=1.45)
    return (x, y, w, h)


def diamond(ax, cx, cy, w, h, text, fs=8.6):
    """画判定用的菱形节点。"""
    pts = [(cx, cy + h / 2), (cx + w / 2, cy),
           (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(plt.Polygon(pts, closed=True, linewidth=1.4,
                             edgecolor=C_DEC, facecolor=C_DEC,
                             alpha=0.16, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color=C_TEXT, zorder=3, linespacing=1.4)
    return (cx - w / 2, cy - h / 2, w, h)


def arrow(ax, a, b, label=None, ls='-', color=None, rad=0.0, lpos=0.5):
    """从节点 a 到节点 b 画箭头，可选标注。"""
    color = color or C_GREY
    p = FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11,
                        linewidth=1.3, linestyle=ls, color=color,
                        connectionstyle='arc3,rad=%.2f' % rad, zorder=1,
                        shrinkA=1, shrinkB=1)
    ax.add_patch(p)
    if label:
        ax.text((a[0] + b[0]) / 2 + 0.012,
                (a[1] + b[1]) / 2 + (lpos - 0.5) * 0.03,
                label, fontsize=7.8, color=color, ha='left', va='center',
                style='italic', zorder=4,
                bbox=dict(boxstyle='round,pad=0.16', fc='white',
                          ec='none', alpha=0.88))


def main():
    ap = argparse.ArgumentParser(description='绘制 Fig.1 方法流程图')
    ap.add_argument('--dpi', type=int, default=600)
    ap.add_argument('--out', default=os.path.join(ROOT, 'figures', 'fig1.png'))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # ---- 阶段标题 ----
    for tx, tt in [(0.135, '1  Detection'),
                   (0.475, '2  Budget control'),
                   (0.815, '3  Densification')]:
        ax.text(tx, 0.965, tt, fontsize=9.6, fontweight='bold',
                color=C_TEXT, ha='center', va='center')
        ax.plot([tx - 0.135, tx + 0.135], [0.945, 0.945],
                color=C_GREY, lw=0.9, alpha=0.5)

    # ---- 列 1：细长检测 ----
    b1 = box(ax, 0.035, 0.795, 0.20, 0.105,
             'All Gaussians\nat iteration $t$', C_BOX, bold=True)
    b2 = box(ax, 0.035, 0.655, 0.20, 0.105,
             'Scale anisotropy\n$r_i = s_{\\max,i} / s_{\\min,i}$', C_BOX)
    b3 = box(ax, 0.035, 0.515, 0.20, 0.105,
             'Thin candidate set\n$\\mathcal{T} = \\{i : r_i > 3.0\\}$', C_BOX)
    b4 = box(ax, 0.035, 0.345, 0.20, 0.135,
             'Thin fraction\n$\\rho = |\\mathcal{T}| / N$\n\n'
             '(shape fact, not gated)', C_BOX, fs=8.6)

    ax.text(0.135, 0.235,
            'threshold 3.0 from --thin_ratio',
            fontsize=7.4, color=C_GREY, ha='center', style='italic')

    arrow(ax, (0.135, b1[1]), (0.135, b2[1] + b2[3]))
    arrow(ax, (0.135, b2[1]), (0.135, b3[1] + b3[3]))
    arrow(ax, (0.135, b3[1]), (0.135, b4[1] + b4[3]))

    # ---- 列 2：占比断路器（yes/no 两支并列，汇入降阈，连线不交叉）----
    d1 = diamond(ax, 0.475, 0.760, 0.20, 0.115,
                 '$\\rho \\leq 0.15$ ?\n(frac_cap)')
    b5 = box(ax, 0.298, 0.545, 0.168, 0.095,
             'Admit all\nof $\\mathcal{T}$', C_OUT, fs=8.8)
    b6 = box(ax, 0.484, 0.545, 0.168, 0.115,
             'Admit top-$k$ by $r_i$,\n$k = \\lfloor 0.15\\,N \\rfloor$\n'
             '(gate $g_i$)', C_DEC, fs=8.0)
    b7 = box(ax, 0.375, 0.175, 0.20, 0.095,
             'Reduced threshold\n$\\tau_i = 0.3\\,\\tau_0$ if $g_i$', C_DEC,
             fs=8.6)

    arrow(ax, (0.438, 0.718), (b5[0] + b5[2] / 2, b5[1] + b5[3]), label='yes')
    arrow(ax, (0.512, 0.718), (b6[0] + b6[2] / 2, b6[1] + b6[3]), label='no')
    arrow(ax, (b5[0] + b5[2] / 2, b5[1]), (0.425, b7[1] + b7[3]))
    arrow(ax, (b6[0] + b6[2] / 2, b6[1]), (0.525, b7[1] + b7[3]))
    # 跨列：检测结果进入断路器（菱形左顶点 x=0.375）
    arrow(ax, (b4[0] + b4[2], 0.412), (0.371, 0.760), rad=-0.15)

    ax.text(0.475, 0.075,
            'breaks the positive feedback loop\n'
            'threshold reduction -> more thin children',
            fontsize=7.4, color=C_GREY, ha='center', style='italic',
            linespacing=1.4)

    # ---- 列 3：致密化 ----
    b8 = box(ax, 0.715, 0.585, 0.20, 0.125,
             'Position gradient\ntest on $\\tau_i$', C_BOX)
    b9 = box(ax, 0.715, 0.425, 0.20, 0.125,
             'Split along major axis\n(2 children)', C_BOX)
    b10 = box(ax, 0.715, 0.265, 0.20, 0.125,
              'Short-axis retention\n$s_{\\min}$ preserved', C_BOX, fs=8.7)
    b11 = box(ax, 0.715, 0.105, 0.20, 0.105,
              'Updated scene\nat $t+1$', C_OUT, bold=True)

    arrow(ax, (b7[0] + b7[2], 0.222), (b8[0] - 0.004, 0.647), rad=0.18)
    arrow(ax, (0.815, b8[1]), (0.815, b9[1] + b9[3]))
    arrow(ax, (0.815, b9[1]), (0.815, b10[1] + b10[3]))
    arrow(ax, (0.815, b10[1]), (0.815, b11[1] + b11[3]))

    ax.text(0.815, 0.045,
            'gradient scale 0.3 from --thin_grad_scale',
            fontsize=7.4, color=C_GREY, ha='center', style='italic')

    # ---- 顶部说明条（大标题省略，图注中已含方法名，避免被误读为第四个阶段）----

    fig.tight_layout(pad=0.4)
    fig.savefig(a.out, dpi=a.dpi)
    plt.close(fig)
    print('  -> %s (dpi=%d)' % (a.out, a.dpi))


if __name__ == '__main__':
    main()
