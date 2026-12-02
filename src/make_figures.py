# -*- coding: utf-8 -*-
"""生成示意图（给学生看进展用）"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 中文字体
for fp in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf']:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams['font.sans-serif'] = [
            font_manager.FontProperties(fname=fp).get_name()]
        break
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 130
plt.rcParams['savefig.bbox'] = 'tight'

COLORS = {'uniform': '#4878CF', 'random': '#999999',
          'sharpest': '#EE854A', 'ours': '#D1495B'}
LABELS = {'uniform': '均匀抽帧(现行做法)', 'random': '随机抽帧',
          'sharpest': '分块最清晰', 'ours': '本方法(覆盖度驱动)'}


def load(res_dir, scene):
    d = np.load(os.path.join(res_dir, f'{scene}_analysis.npz'),
                allow_pickle=True)
    import json
    with open(os.path.join(res_dir, f'{scene}_metrics.json'),
              encoding='utf-8') as f:
        rec = json.load(f)
    return d, rec


def fig1_problem(d, scene, out):
    """图1：问题说明——冗余与漏采并存"""
    fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    n = len(d['quality'])
    x = np.arange(n)

    ax[0].plot(x, d['lap_var'], lw=1.1, color='#333')
    ax[0].axhline(np.percentile(d['lap_var'], 15), color='r', ls='--', lw=1,
                  label='模糊阈值(15%分位)')
    blur = d['lap_var'] < np.percentile(d['lap_var'], 15)
    ax[0].scatter(x[blur], d['lap_var'][blur], s=14, color='r', zorder=3,
                  label=f'模糊帧 ({blur.sum()}张)')
    ax[0].set_ylabel('清晰度\n(拉普拉斯方差)')
    ax[0].legend(fontsize=8, loc='upper right')
    ax[0].set_title(f'{scene} 场景：视频抽帧的两个问题', fontsize=12, pad=8)

    ov = d['overlap'].astype(np.float32)
    adj = np.array([ov[i, i + 1] for i in range(n - 1)] + [np.nan])
    ax[1].plot(x, adj, lw=1.1, color='#4878CF')
    ax[1].axhline(0.8, color='r', ls='--', lw=1, label='高冗余阈值 0.8')
    hi = adj > 0.8
    ax[1].fill_between(x, 0, 1, where=hi, color='r', alpha=.18,
                       label=f'冗余区间 ({int(hi.sum())}帧)')
    ax[1].set_ylabel('相邻帧共视重叠率')
    ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=8, loc='lower right')

    ax[2].plot(x, d['rot_deg'], lw=1.1, color='#6ACC64')
    thr = np.percentile(d['rot_deg'], 85)
    ax[2].axhline(thr, color='r', ls='--', lw=1, label='快速转向阈值(85%分位)')
    fast = d['rot_deg'] > thr
    ax[2].fill_between(x, 0, d['rot_deg'].max(), where=fast, color='orange',
                       alpha=.25, label=f'快速转向 ({int(fast.sum())}帧, 易漏采)')
    ax[2].set_ylabel('相邻帧光轴转角(度)')
    ax[2].set_xlabel('视频帧序号')
    ax[2].legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print('saved', out)


def fig2_camera_3d(d, scene, out, K=25):
    """图2：相机轨迹俯视图 + 两种策略选中的帧"""
    c = d['centers']
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, m in zip(axes, ['uniform', 'ours']):
        sel = d[f'{m}_{K}']
        ax.plot(c[:, 0], c[:, 2], '-', color='#ccc', lw=1, zorder=1,
                label='相机轨迹(全部帧)')
        ax.scatter(c[:, 0], c[:, 2], s=6, color='#bbb', zorder=2)
        ax.scatter(c[sel, 0], c[sel, 2], s=52, color=COLORS[m],
                   edgecolor='k', linewidth=.6, zorder=3,
                   label=f'{LABELS[m]} K={K}')
        # 朝向箭头
        f = d['forwards'][sel]
        sc = np.ptp(c[:, [0, 2]]) * 0.05
        ax.quiver(c[sel, 0], c[sel, 2], f[:, 0] * sc, f[:, 2] * sc,
                  color=COLORS[m], width=.005, alpha=.75, zorder=4)
        ax.set_xlabel('X'); ax.set_ylabel('Z')
        ax.set_title(LABELS[m], fontsize=11)
        ax.legend(fontsize=8); ax.set_aspect('equal', 'datalim')
        ax.grid(alpha=.25)
    fig.suptitle(f'{scene} 场景：相机位置与朝向分布（俯视）', fontsize=12)
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print('saved', out)


def fig3_metrics(rec, scene, out):
    """图3：各策略在不同帧数下的覆盖度指标对比"""
    methods = ['uniform', 'random', 'sharpest', 'ours']
    Ks = sorted(set(r['K'] for r in rec))
    items = [('max_view_gap', '最大视角空洞 ↓', True),
             ('point_coverage', '稀疏点覆盖率 ↑', False),
             ('angular_uniformity', '朝向分布均匀度 ↑', False),
             ('mean_quality', '平均清晰度 ↑', False)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (key, title, lower_better) in zip(axes, items):
        for m in methods:
            y = [next(r[key] for r in rec if r['K'] == k and r['method'] == m)
                 for k in Ks]
            ax.plot(Ks, y, 'o-', color=COLORS[m], label=LABELS[m],
                    lw=2 if m == 'ours' else 1.3,
                    ms=6 if m == 'ours' else 4,
                    zorder=3 if m == 'ours' else 2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('选中帧数 K')
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7.5, loc='upper right')
    fig.suptitle(f'{scene} 场景：四种关键帧选择策略对比'
                 '（↓越低越好，↑越高越好）', fontsize=12)
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print('saved', out)


def fig4_timeline(d, scene, out, K=25):
    """图4：时间轴上的选帧分布对比"""
    n = len(d['quality'])
    methods = ['uniform', 'random', 'sharpest', 'ours']
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for i, m in enumerate(methods):
        sel = d[f'{m}_{K}']
        y = np.full(len(sel), len(methods) - i)
        ax.scatter(sel, y, s=40, color=COLORS[m], edgecolor='k', linewidth=.5)
        ax.hlines(len(methods) - i, 0, n - 1, color='#eee', lw=6, zorder=0)
    q = d['quality']
    ax.plot(np.arange(n), q * 0.7 + 0.15, color='#888', lw=.9, alpha=.8,
            label='帧清晰度(归一化)')
    ax.set_yticks(range(1, len(methods) + 1))
    ax.set_yticklabels([LABELS[m] for m in methods[::-1]], fontsize=9)
    ax.set_xlabel('视频帧序号')
    ax.set_title(f'{scene} 场景：K={K} 时各策略选中帧在时间轴上的分布',
                 fontsize=11)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(-3, n + 2)
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='../results')
    ap.add_argument('--scene', default='truck')
    ap.add_argument('--out', default='../figures')
    ap.add_argument('--K', type=int, default=25)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, rec = load(a.res, a.scene)
    s = a.scene
    fig1_problem(d, s, os.path.join(a.out, f'fig1_{s}_problem.png'))
    fig2_camera_3d(d, s, os.path.join(a.out, f'fig2_{s}_camera.png'), a.K)
    fig3_metrics(rec, s, os.path.join(a.out, f'fig3_{s}_metrics.png'))
    fig4_timeline(d, s, os.path.join(a.out, f'fig4_{s}_timeline.png'), a.K)
