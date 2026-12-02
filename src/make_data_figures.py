# -*- coding: utf-8 -*-
"""数据处理前后对比图

面向"给学生看进展"和后续论文用图，四张：
  图A  数据规模总览：各场景原始帧数 vs 处理后可用训练帧
  图B  处理前后质量分布：全部候选帧 vs 各策略选出帧的清晰度
  图C  视角覆盖对比：处理前后相机分布（俯视轨迹）
  图D  数据集构建汇总：子集数量、磁盘占用、测试集一致性验证
"""
import os
import sys
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 中文字体
_FONT = 'C:/Windows/Fonts/msyh.ttc'
if os.path.exists(_FONT):
    font_manager.fontManager.addfont(_FONT)
    plt.rcParams['font.family'] = font_manager.FontProperties(
        fname=_FONT).get_name()
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 130

COLORS = {'uniform': '#4878CF', 'random': '#999999',
          'sharpest': '#EE854A', 'ours': '#D1495B'}
LABELS = {'uniform': '均匀抽帧', 'random': '随机抽帧',
          'sharpest': '分块最清晰', 'ours': '本方法'}
METHODS = ('uniform', 'random', 'sharpest', 'ours')


def load_manifest(prepared='prepared'):
    with open(os.path.join(prepared, 'manifest.json'),
              encoding='utf-8') as f:
        return json.load(f)


def fig_a_scale(mf, out):
    """图A：数据规模总览 —— 原始 / 候选 / 测试 / 各K子集"""
    stats = mf['stats']
    names = sorted(stats.keys())
    short = [n.split('/')[-1] for n in names]
    n_raw = [stats[n]['n_frames'] for n in names]
    n_cand = [stats[n]['n_cand'] for n in names]
    n_test = [stats[n]['n_test'] for n in names]

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(names))
    w = 0.38
    ax[0].bar(x - w / 2, n_raw, w, label='原始帧数', color='#B0B7C3')
    ax[0].bar(x + w / 2, n_cand, w, label='训练候选帧', color='#4878CF')
    ax[0].bar(x + w / 2, n_test, w, bottom=n_cand,
              label='固定测试帧', color='#D1495B')
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(short, rotation=38, ha='right', fontsize=8.5)
    ax[0].set_ylabel('帧数')
    ax[0].set_title(f'处理前后帧数划分（测试集按 1/{mf["llffhold"]} 固定）',
                    fontsize=11)
    ax[0].legend(fontsize=8.5, loc='upper left',
                 bbox_to_anchor=(0.005, 0.86), framealpha=0.9)
    ax[0].set_ylim(0, max(n_raw) * 1.16)
    ax[0].grid(axis='y', alpha=0.3)
    for i, (r, c) in enumerate(zip(n_raw, n_cand)):
        ax[0].text(i - w / 2, r + 4, str(r), ha='center', fontsize=7)

    # 右图：累计可训练数据量
    ks = sorted(set(s['K'] for s in mf['subsets']
                    if s['method'] != 'full'))
    tot_raw = sum(n_raw)
    tot_cand = sum(n_cand)
    bars = ['原始\n全部帧', '候选\n(去测试集)'] + [f'K={k}\n×11场景' for k in ks]
    vals = [tot_raw, tot_cand] + [k * len(names) for k in ks]
    cols = ['#B0B7C3', '#4878CF'] + ['#7FB069'] * len(ks)
    ax[1].bar(bars, vals, color=cols)
    for i, v in enumerate(vals):
        ax[1].text(i, v + tot_raw * 0.015, str(v), ha='center', fontsize=8.5)
    ax[1].set_ylabel('累计帧数')
    ax[1].set_title(f'可用于训练的数据总量（{len(names)} 个场景汇总）',
                    fontsize=11)
    ax[1].grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('  ->', out)


def _scene_quality(scene_dir, cache):
    """从缓存读清晰度，返回归一化质量分"""
    d = np.load(cache)
    lap, hf = d['lap_var'], d['hf_ratio']

    def nz(x):
        lo, hi = np.percentile(x, 5), np.percentile(x, 95)
        return np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)
    return 0.5 * nz(lap) + 0.5 * nz(hf), lap


def fig_b_quality(mf, prepared, cache_dir, out, scene='tandt/truck'):
    """图B：处理前后的帧质量分布对比"""
    from colmap_io import load_colmap_frames
    from export_subset import split_holdout

    sdir = os.path.join('data', *scene.split('/'))
    frames = load_colmap_frames(sdir)
    cache = os.path.join(cache_dir,
                         f'{scene.replace("/", "_")}_sharp.npz')
    quality, lap = _scene_quality(sdir, cache)
    cand, test = split_holdout(frames, mf['llffhold'])
    name2i = {f.name: i for i, f in enumerate(frames)}

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))

    # 左：候选帧质量直方图 + 模糊帧阈值
    q_cand = quality[cand]
    thr = np.percentile(q_cand, 15)
    ax[0].hist(q_cand, bins=30, color='#B0B7C3',
               edgecolor='white', label='全部候选帧')
    ax[0].axvline(thr, color='#D1495B', ls='--', lw=1.6,
                  label=f'低质量阈值 (P15={thr:.2f})')
    n_blur = int((q_cand < thr).sum())
    ax[0].set_xlabel('归一化质量分')
    ax[0].set_ylabel('帧数')
    ax[0].set_title(f'处理前：{len(cand)} 帧候选，其中 {n_blur} 帧偏模糊',
                    fontsize=10.5)
    ax[0].legend(fontsize=8)

    # 中：各策略选出帧的质量箱线图
    K = 25
    data, labs, cols = [], [], []
    for m in METHODS:
        rec = next((s for s in mf['subsets'] if s['scene'] == scene
                    and s['method'] == m and s['K'] == K), None)
        if rec is None:
            continue
        with open(os.path.join(rec['dir'], 'subset_meta.json'),
                  encoding='utf-8') as f:
            meta = json.load(f)
        idx = [name2i[n] for n in meta['train_names']]
        data.append(quality[idx])
        labs.append(LABELS[m])
        cols.append(COLORS[m])
    bp = ax[1].boxplot(data, tick_labels=labs, patch_artist=True,
                       widths=0.55)
    for p, c in zip(bp['boxes'], cols):
        p.set_facecolor(c)
        p.set_alpha(0.75)
    for med in bp['medians']:
        med.set_color('black')
    ax[1].axhline(np.mean(q_cand), color='gray', ls=':', lw=1.4,
                  label=f'候选帧均值 {np.mean(q_cand):.2f}')
    ax[1].set_ylabel('归一化质量分')
    ax[1].set_title(f'处理后：K={K} 时各策略选出帧的质量', fontsize=10.5)
    ax[1].legend(fontsize=8)
    ax[1].tick_params(axis='x', labelsize=8.5)
    ax[1].grid(axis='y', alpha=0.3)

    # 右：均值随 K 变化
    ks = sorted(set(s['K'] for s in mf['subsets']
                    if s['method'] != 'full'))
    for m in METHODS:
        ys = []
        for k in ks:
            rec = next((s for s in mf['subsets'] if s['scene'] == scene
                        and s['method'] == m and s['K'] == k), None)
            ys.append(rec['mean_quality'] if rec else np.nan)
        ax[2].plot(ks, ys, 'o-', color=COLORS[m], label=LABELS[m], lw=1.8)
    ax[2].axhline(np.mean(q_cand), color='gray', ls=':', lw=1.4,
                  label='候选帧均值')
    ax[2].set_xlabel('选帧数 K')
    ax[2].set_ylabel('平均质量分')
    ax[2].set_title('选出帧的平均质量随 K 的变化', fontsize=10.5)
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)

    fig.suptitle(f'图B  帧质量：处理前后对比（场景 {scene}）',
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('  ->', out)


def fig_c_coverage(mf, out, scene='tandt/truck', K=25):
    """图C：视角覆盖 —— 处理前全部帧 vs 处理后选出帧（俯视轨迹）"""
    from colmap_io import load_colmap_frames
    from export_subset import split_holdout

    sdir = os.path.join('data', *scene.split('/'))
    frames = load_colmap_frames(sdir)
    cand, test = split_holdout(frames, mf['llffhold'])
    name2i = {f.name: i for i, f in enumerate(frames)}
    C = np.stack([f.center for f in frames])
    F = np.stack([f.forward for f in frames])
    # 取方差最小的轴作为"上"方向，其余两轴构成俯视平面
    up = int(np.argmin(C.std(axis=0)))
    ax_a, ax_b = [i for i in range(3) if i != up]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.1))
    span = max(np.ptp(C[:, ax_a]), np.ptp(C[:, ax_b])) * 0.6

    for ax, m in zip(axes, METHODS):
        rec = next((s for s in mf['subsets'] if s['scene'] == scene
                    and s['method'] == m and s['K'] == K), None)
        with open(os.path.join(rec['dir'], 'subset_meta.json'),
                  encoding='utf-8') as f:
            meta = json.load(f)
        idx = np.array([name2i[n] for n in meta['train_names']])

        # 处理前：全部候选帧（灰色轨迹）
        ax.plot(C[cand, ax_a], C[cand, ax_b], '-', color='#DDDDDD',
                lw=1.0, zorder=1)
        ax.scatter(C[cand, ax_a], C[cand, ax_b], s=9, c='#C4C9D0',
                   zorder=2, label=f'候选帧 ({len(cand)})')
        # 处理后：选中帧 + 朝向
        ax.scatter(C[idx, ax_a], C[idx, ax_b], s=48, c=COLORS[m],
                   edgecolors='white', linewidths=0.8, zorder=4,
                   label=f'选中帧 ({len(idx)})')
        # 朝向箭头：用 quiver 的数据坐标模式，长度约为场景跨度的 8%
        arr = span * 0.14
        ax.quiver(C[idx, ax_a], C[idx, ax_b],
                  F[idx, ax_a] * arr, F[idx, ax_b] * arr,
                  color=COLORS[m], angles='xy', scale_units='xy', scale=1,
                  width=0.011, headwidth=3.2, headlength=4,
                  alpha=0.9, zorder=3)

        # 量化最大视角空洞：每个未选候选帧到最近选中帧的距离，取最大
        sel_c = C[idx][:, [ax_a, ax_b]]
        rest = np.array([i for i in cand if i not in set(idx.tolist())])
        d = np.linalg.norm(
            C[rest][:, None, [ax_a, ax_b]] - sel_c[None, :, :], axis=2)
        gap = float(d.min(axis=1).max())
        worst = rest[int(np.argmax(d.min(axis=1)))]
        # 在空洞最严重的位置画个圈标出来
        ax.scatter(C[worst, ax_a], C[worst, ax_b], s=180,
                   facecolors='none', edgecolors='#333333',
                   linewidths=1.4, linestyles='--', zorder=5)
        ax.set_title(f'{LABELS[m]}\n最大视角空洞 {gap:.2f}',
                     fontsize=10.5, color=COLORS[m])
        ax.set_aspect('equal')
        ax.legend(fontsize=7.5, loc='best')
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.25)

    fig.suptitle(f'图C  视角覆盖：处理前后对比（{scene}，K={K}，'
                 f'箭头为相机朝向）', fontsize=12, y=1.03)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('  ->', out)


def dir_size_mb(path):
    """统计目录占用，区分逻辑体积与物理体积

    Returns:
        (logical_mb, physical_mb)
        logical  —— 每个文件引用都计入（等价于逐份复制的体积）
        physical —— 硬链接共享的 inode 只计一次（实际磁盘占用）
    """
    seen = set()
    logical = physical = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                st = os.stat(os.path.join(root, fn))
            except OSError:
                continue
            logical += st.st_size
            key = (st.st_dev, st.st_ino)
            if st.st_nlink > 1:
                if key in seen:
                    continue
                seen.add(key)
            physical += st.st_size
    return logical / 1024 / 1024, physical / 1024 / 1024


def verify_consistency(mf):
    """校验：同一场景下所有子集的测试集必须完全相同，
    且训练帧与测试帧不得有交集。这是 PSNR 可比的前提。"""
    by_scene = {}
    for s in mf['subsets']:
        by_scene.setdefault(s['scene'], []).append(s)
    rows = []
    for scene, subs in sorted(by_scene.items()):
        ref, same, leak = None, True, 0
        for s in subs:
            with open(os.path.join(s['dir'], 'subset_meta.json'),
                      encoding='utf-8') as f:
                meta = json.load(f)
            tset = tuple(sorted(meta['test_names']))
            if ref is None:
                ref = tset
            elif tset != ref:
                same = False
            leak += len(set(meta['train_names']) & set(meta['test_names']))
        rows.append({'scene': scene, 'n_subsets': len(subs),
                     'n_test': len(ref), 'test_identical': same,
                     'leak': leak})
    return rows


def fig_d_summary(mf, prepared, out):
    """图D：构建结果汇总 + 测试集一致性校验"""
    rows = verify_consistency(mf)
    subs = [s for s in mf['subsets'] if s['method'] != 'full']

    fig = plt.figure(figsize=(13.5, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1.5])

    # 左：各 K 值相对候选帧的抽帧率（越低说明省下的训练量越多）
    ax0 = fig.add_subplot(gs[0])
    ks = sorted(set(s['K'] for s in subs))
    short = [r['scene'].split('/')[-1] for r in rows]
    y = np.arange(len(rows))
    h = 0.8 / len(ks)
    greens = plt.cm.viridis(np.linspace(0.15, 0.8, len(ks)))
    for j, k in enumerate(ks):
        ratio = [k / mf['stats'][r['scene']]['n_cand'] * 100 for r in rows]
        ax0.barh(y + j * h - 0.4 + h / 2, ratio, h,
                 color=greens[j], label=f'K={k}')
    ax0.set_yticks(y)
    ax0.set_yticklabels(short, fontsize=8)
    ax0.set_xlabel('训练帧占候选帧比例 (%)')
    ax0.set_title('各 K 值的抽帧率', fontsize=10.5)
    ax0.legend(fontsize=7.5)
    ax0.grid(axis='x', alpha=0.3)

    # 中：磁盘占用（硬链接省下的空间）
    ax1 = fig.add_subplot(gs[1])
    logical, physical = dir_size_mb(prepared)
    ax1.bar(['逐份复制', '硬链接\n(实际)'],
            [logical / 1024, physical / 1024],
            color=['#B0B7C3', '#7FB069'])
    for i, v in enumerate([logical / 1024, physical / 1024]):
        ax1.text(i, v, f'{v:.1f} GB', ha='center', va='bottom', fontsize=9)
    ax1.set_ylabel('磁盘占用 (GB)')
    ax1.set_title(f'硬链接节省 {(1-physical/max(logical,1e-9))*100:.0f}% 空间',
                  fontsize=10.5)
    ax1.grid(axis='y', alpha=0.3)

    # 右：一致性校验表
    ax2 = fig.add_subplot(gs[2])
    ax2.axis('off')
    tbl = [['场景', '子集数', '测试帧', '测试集一致', '训练/测试重叠']]
    for r in rows:
        tbl.append([r['scene'].split('/')[-1], str(r['n_subsets']),
                    str(r['n_test']),
                    'OK' if r['test_identical'] else 'FAIL',
                    str(r['leak'])])
    t = ax2.table(cellText=tbl[1:], colLabels=tbl[0],
                  loc='center', cellLoc='center')
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.22)
    for j in range(5):
        t[0, j].set_facecolor('#4878CF')
        t[0, j].set_text_props(color='white', weight='bold')
    for i in range(1, len(tbl)):
        ok = tbl[i][3] == 'OK' and tbl[i][4] == '0'
        t[i, 3].set_facecolor('#DFF0D8' if ok else '#F2DEDE')
        t[i, 4].set_facecolor('#DFF0D8' if tbl[i][4] == '0' else '#F2DEDE')
    ax2.set_title('测试集一致性校验（PSNR 可比的前提）',
                  fontsize=10.5, pad=14)

    fig.suptitle(f'图D  数据集构建汇总：{len(mf["stats"])} 场景 / '
                 f'{len(mf["subsets"])} 个训练子集', fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('  ->', out)
    return rows


def main():
    ap = argparse.ArgumentParser(description='生成数据处理前后对比图')
    ap.add_argument('--prepared', default='prepared')
    ap.add_argument('--cache', default='results/cache')
    ap.add_argument('--figdir', default='figures')
    ap.add_argument('--scene', default='tandt/truck')
    ap.add_argument('--k', type=int, default=25)
    args = ap.parse_args()

    mf = load_manifest(args.prepared)
    os.makedirs(args.figdir, exist_ok=True)
    tag = args.scene.replace('/', '_')
    print('生成对比图：')
    fig_a_scale(mf, os.path.join(args.figdir, 'figA_数据规模.png'))
    fig_b_quality(mf, args.prepared, args.cache,
                  os.path.join(args.figdir, f'figB_质量对比_{tag}.png'),
                  scene=args.scene)
    fig_c_coverage(mf, os.path.join(
        args.figdir, f'figC_覆盖对比_{tag}.png'),
        scene=args.scene, K=args.k)
    rows = fig_d_summary(mf, args.prepared,
                         os.path.join(args.figdir, 'figD_构建汇总.png'))

    bad = [r for r in rows if not r['test_identical'] or r['leak']]
    print('\n一致性校验:', ' 全部通过' if not bad else f' {len(bad)} 个场景异常')
    for r in bad:
        print('  !', r)


if __name__ == '__main__':
    main()
