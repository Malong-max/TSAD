# -*- coding: utf-8 -*-
"""汇总实验结果为论文表格

扫描 output/{variant}_{scene}/ 下的评测 JSON，生成：
  1. 主实验表：全局三指标 + 掩膜内三指标 + 净差距（base vs ours）
  2. 消融表：A0-A4 五组对比
  3. 效率表：高斯数量、细长占比、split 触发次数
  4. Markdown 与 CSV 双格式，可直接粘进论文

输入来源（均为 eval_masked.py 与 run_experiments.py 的产物）：
  output/<exp>/eval_masked.json      三指标分区评测
  output/<exp>/thin_combined_log.json 致密化行为（仅 ours 组）
  output/<exp>/results.json          官方 metrics.py 全局指标（可选）

## 用法

    python src/collect_results.py                 # 汇总全部已有结果
    python src/collect_results.py --scenes bicycle truck
    python src/collect_results.py --variants A0 A3
    python src/collect_results.py --out-dir results/tables

缺失的实验会被标记为 N/A 而不是静默跳过 —— 论文表格里的空洞必须显式可见。
"""
import os
import sys
import json
import csv
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# 与 run_experiments.py 保持一致的命名约定
VARIANTS = ('A0', 'A1', 'A2', 'A3', 'A4', 'A5')
VARIANT_DESC = {
    'A0': '3DGS 官方',
    'A1': '仅逐高斯阈值',
    'A2': '仅细长感知',
    'A3': '完整方法(含断路器)',
    'A4': '全局阈值(双侧)',
    'A5': '完整方法但无断路器',
}
SCENES = ('bicycle', 'garden', 'kitchen', 'room', 'truck',
          'counter', 'bonsai')


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def collect(scene, variant):
    """读取单个实验的全部结果，返回 dict 或 None"""
    d = os.path.join(ROOT, 'output', '{}_{}'.format(variant, scene))
    ev = load_json(os.path.join(d, 'eval_masked.json'))
    lg = load_json(os.path.join(d, 'thin_combined_log.json'))
    rs = load_json(os.path.join(d, 'results.json'))

    if ev is None and lg is None and rs is None:
        return None

    row = {'scene': scene, 'variant': variant, 'dir': d,
           'has_eval': ev is not None, 'has_log': lg is not None,
           'has_official': rs is not None}

    if ev is not None:
        agg = ev['agg']
        row.update({
            'psnr_all': agg.get('psnr_all'),
            'ssim_all': agg.get('ssim_all'),
            'lpips_all': agg.get('lpips_all'),
            'psnr_in': agg.get('psnr_in'),
            'ssim_in': agg.get('ssim_in'),
            'lpips_in': agg.get('lpips_in'),
            'psnr_ctrl': agg.get('psnr_ctrl'),
            'ssim_ctrl': agg.get('ssim_ctrl'),
            'lpips_ctrl': agg.get('lpips_ctrl'),
            'gap_psnr': agg.get('gap_psnr'),
            'gap_ssim': agg.get('gap_ssim'),
            'gap_lpips': agg.get('gap_lpips'),
            # 逐像素精确口径：只统计掩膜内像素本身，不含 patch 里的背景。
            # 与 patch 口径可能符号相反（实测 bicycle：patch 说细长区差
            # 1.09 dB，逐像素说好 0.34 dB），两者必须同时看，只报一个会
            # 误导立论。
            'psnr_in_w': agg.get('psnr_in_w'),
            'psnr_ctrl_w': agg.get('psnr_ctrl_w'),
            'psnr_out_w': agg.get('psnr_out_w'),
            'mask_ratio': agg.get('mask_ratio'),
            'n_views': agg.get('n_views'),
            'patch_size': agg.get('patch_size'),
            'resolution': (ev.get('config') or {}).get('resolution'),
        })

    if lg is not None:
        sl = lg.get('split_log') or [{}]
        row.update({
            'installed': lg.get('installed'),
            'n_split_events': lg.get('n_split_events'),
            'final_iteration': lg.get('final_iteration'),
            'n_gaussians': sl[-1].get('n_total'),
            'thin_frac': sl[-1].get('thin_frac_all'),
        })

    # 官方 metrics.py 的 test 集指标（若已跑过）
    if rs is not None:
        for k in rs:
            if isinstance(rs[k], dict) and 'PSNR' in rs[k]:
                row['official_psnr'] = rs[k]['PSNR']
                row['official_ssim'] = rs[k]['SSIM']
                row['official_lpips'] = rs[k].get('LPIPS')
                break

    return row


def fmt(v, nd=4, na='N/A'):
    """格式化数值；缺失显式显示 N/A，绝不静默跳过"""
    if v is None:
        return na
    if isinstance(v, float):
        if v != v:                      # NaN
            return na
        return '{:.{}f}'.format(v, nd)
    return str(v)


def delta(ours, base, nd=4):
    """ours - base，任一侧缺失则 N/A"""
    if ours is None or base is None:
        return 'N/A'
    try:
        return '{:+.{}f}'.format(float(ours) - float(base), nd)
    except (TypeError, ValueError):
        return 'N/A'


# patch LPIPS 合理上界。lpipsPyTorch(vgg) 单图输出通常 <1，超过 1 几乎
# 只能是旧代码 batch 求和没除回 n_patch（见 eval_masked.py:156-160）。
_LPIPS_MAX = 1.0


def check_comparability(rows):
    """按场景检查两组是否真的可比，返回 {scene: [问题,...]}

    这张汇总表此前的致命缺陷：它把不同分辨率评测出来的指标并排放进
    同一张表，却不做任何一致性检查。低分辨率评测天然占便宜（降采样
    抹平高频误差），于是 kitchen 出现过 A0 全分辨率、A5 半分辨率，
    凭空造出 +1.17 dB 的假增益。表格越"好看"越危险，因为它会被直接
    誊进论文。这里做最小闸门：同场景内评测分辨率必须一致，且 patch
    LPIPS 不得越界（越界=旧代码未修，LPIPS 列不可信）。
    """
    by_scene = {}
    for r in rows:
        if not r.get('has_eval'):
            continue
        by_scene.setdefault(r['scene'], []).append(r)

    issues = {}
    for scene, rs in by_scene.items():
        probs = []
        res = set(r.get('resolution') for r in rs
                  if r.get('resolution') is not None)
        if len(res) > 1:
            detail = ', '.join('%s=%s' % (r['variant'], r.get('resolution'))
                               for r in rs)
            probs.append('评测分辨率不一致（%s）：低分辨率评测会虚增指标，'
                         '该场景所有 Δ 均不可信' % detail)
        infl = [(r['variant'], r.get('lpips_in')) for r in rs
                if r.get('lpips_in') is not None
                and r['lpips_in'] > _LPIPS_MAX]
        if infl:
            probs.append('patch LPIPS 越界（%s）：旧代码未除以 n_patch，'
                         '真值约为其 1/64，LPIPS 列不可用'
                         % ', '.join('%s=%.3f' % (v, x) for v, x in infl))
        if probs:
            issues[scene] = probs
    return issues


# --------------------------------------------------------------- 表格生成

def table_main(rows, scenes):
    """主实验表：A0 vs A3，全局 + 掩膜内"""
    idx = {(r['scene'], r['variant']): r for r in rows}
    out = []
    out.append('## 表 1  主实验：基线 vs 完整方法\n')
    out.append('| 场景 | 组 | PSNR↑ | SSIM↑ | LPIPS↓ | '
               '掩膜内PSNR↑ | 掩膜内SSIM↑ | 掩膜内LPIPS↓ | 净差距PSNR |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    for s in scenes:
        for v in ('A0', 'A3'):
            r = idx.get((s, v))
            if r is None:
                out.append('| {} | {} | N/A | N/A | N/A | N/A | N/A | '
                           'N/A | N/A |'.format(s, v))
                continue
            out.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} |'
                       .format(s, v,
                               fmt(r.get('psnr_all'), 2),
                               fmt(r.get('ssim_all')),
                               fmt(r.get('lpips_all')),
                               fmt(r.get('psnr_in'), 2),
                               fmt(r.get('ssim_in')),
                               fmt(r.get('lpips_in')),
                               fmt(r.get('gap_psnr'), 3)))
    # 增量行：A3 相对 A0 的变化
    out.append('\n### A3 相对 A0 的增量（正数=更好，LPIPS 为负数=更好）\n')
    out.append('| 场景 | ΔPSNR全局 | ΔSSIM全局 | ΔLPIPS全局 | '
               'ΔPSNR掩膜内 | ΔSSIM掩膜内 | ΔLPIPS掩膜内 |')
    out.append('|---|---|---|---|---|---|---|')
    for s in scenes:
        b, o = idx.get((s, 'A0')), idx.get((s, 'A3'))
        if b is None or o is None:
            out.append('| {} | N/A | N/A | N/A | N/A | N/A | N/A |'.format(s))
            continue
        out.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
            s,
            delta(o.get('psnr_all'), b.get('psnr_all'), 2),
            delta(o.get('ssim_all'), b.get('ssim_all')),
            delta(o.get('lpips_all'), b.get('lpips_all')),
            delta(o.get('psnr_in'), b.get('psnr_in'), 2),
            delta(o.get('ssim_in'), b.get('ssim_in')),
            delta(o.get('lpips_in'), b.get('lpips_in'))))
    return '\n'.join(out)


def table_ablation(rows, scenes):
    """消融表：五组在掩膜内指标上的对比"""
    idx = {(r['scene'], r['variant']): r for r in rows}
    out = []
    out.append('## 表 2  消融实验（掩膜内指标）\n')
    out.append('| 场景 | ' + ' | '.join(
        '{} {}'.format(v, VARIANT_DESC[v]) for v in VARIANTS) + ' |')
    out.append('|---|' + '---|' * len(VARIANTS))
    for metric, label, nd in (('psnr_in', '掩膜内 PSNR', 2),
                              ('ssim_in', '掩膜内 SSIM', 4),
                              ('lpips_in', '掩膜内 LPIPS', 4)):
        out.append('\n**{}**\n'.format(label))
        out.append('| 场景 | ' + ' | '.join(VARIANTS) + ' |')
        out.append('|---|' + '---|' * len(VARIANTS))
        for s in scenes:
            cells = [fmt(idx.get((s, v), {}).get(metric), nd)
                     for v in VARIANTS]
            out.append('| {} | {} |'.format(s, ' | '.join(cells)))
    return '\n'.join(out)


def table_efficiency(rows, scenes):
    """效率表：高斯数量、细长占比、致密化行为"""
    idx = {(r['scene'], r['variant']): r for r in rows}
    out = []
    out.append('## 表 3  效率与致密化行为\n')
    out.append('| 场景 | 组 | 高斯数量 | 细长占比 | split触发次数 | '
               'installed | 最终迭代 |')
    out.append('|---|---|---|---|---|---|---|')
    for s in scenes:
        for v in VARIANTS:
            r = idx.get((s, v))
            if r is None:
                continue
            out.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
                s, v,
                fmt(r.get('n_gaussians'), 0),
                fmt(r.get('thin_frac'), 4),
                fmt(r.get('n_split_events'), 0),
                fmt(r.get('installed')),
                fmt(r.get('final_iteration'), 0)))
    return '\n'.join(out)


def write_csv(rows, path):
    """扁平化 CSV，便于用 Excel / pandas 二次处理"""
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(description='汇总实验结果为论文表格')
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--variants', nargs='*', default=None)
    ap.add_argument('--out-dir', default=os.path.join('results', 'tables'))
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    scenes = args.scenes or list(SCENES)
    variants = args.variants or list(VARIANTS)

    rows = []
    missing = []
    for s in scenes:
        for v in variants:
            r = collect(s, v)
            if r is None:
                missing.append('{}_{}'.format(v, s))
            else:
                rows.append(r)

    print('扫描 output/ 下 {} 个组合，找到 {} 个有结果的实验'.format(
        len(scenes) * len(variants), len(rows)))
    if missing:
        print('缺失 {} 个（表格中显示 N/A）: {}'.format(
            len(missing), ', '.join(missing[:12]) +
            ('...' if len(missing) > 12 else '')))

    if not rows:
        print('\n没有任何实验结果可汇总。请先运行 run_experiments.py')
        return 1

    # 有效性检查：ours 组必须确认方法生效，否则数据不可用
    invalid = [r for r in rows
               if r['variant'] != 'A0' and r.get('has_log')
               and not r.get('installed')]
    if invalid:
        print('\n警告：以下实验 installed=False，方法未生效，数据不可用：')
        for r in invalid:
            print('  - {}_{}'.format(r['variant'], r['scene']))

    # 只保留有评测数据的行进入主表
    eval_rows = [r for r in rows if r.get('has_eval')]
    if not eval_rows:
        print('\n没有 eval_masked.json，无法生成指标表。'
              '请确认 run_experiments.py 的评测步骤已完成。')
        return 1

    md = []
    md.append('# 细长结构感知 3DGS 实验结果汇总\n')
    md.append('> 由 `src/collect_results.py` 自动生成。'
              'N/A 表示该实验尚未完成，不是数值为零。\n')
    md.append('局部指标协议：patch={}px，掩膜内与对照区使用相同 patch '
              '尺寸与数量，度量方式完全一致。\n'.format(
                  eval_rows[0].get('patch_size', '?')))

    # 可比性闸门：分辨率错配 / LPIPS 越界的场景，其 Δ 一律不可信。
    # 必须在表格之前打印，否则读者会先看到"好看"的数字再看警告，为时已晚。
    issues = check_comparability(eval_rows)
    if issues:
        md.append('> ⚠️ **以下场景存在可比性问题，其 Δ 与显著性不可直接进论文**：\n')
        for scene, probs in issues.items():
            for p in probs:
                md.append('> - `{}`：{}\n'.format(scene, p))
        md.append('> 修复：`python src\\reeval_pair.py --scenes <场景> '
                  '--variants A0 <组>`（统一口径重评，不用重训）；'
                  '或 `python src\\audit_resolution.py` 全场景体检。\n')
        print('\n' + '!' * 60)
        print('!! 可比性警告：以下场景的 Δ 不可信，勿直接进论文')
        print('!' * 60)
        for scene, probs in issues.items():
            for p in probs:
                print('  [{}] {}'.format(scene, p))
        print('  修复见 results_summary.md 顶部，或跑 audit_resolution.py\n')

    md.append(table_main(eval_rows, scenes))
    md.append('\n' + table_ablation(eval_rows, scenes))
    md.append('\n' + table_efficiency(rows, scenes))

    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    md_path = os.path.join(out_dir, 'results_summary.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    csv_path = os.path.join(out_dir, 'results_flat.csv')
    write_csv(rows, csv_path)

    print('\nMarkdown 表格 -> {}'.format(md_path))
    print('扁平 CSV      -> {}'.format(csv_path))

    # 控制台打印最关键的一张：A0 vs A3 掩膜内 PSNR
    print('\n' + '=' * 60)
    print('核心结果预览：掩膜内 PSNR（细长结构区域）')
    print('=' * 60)
    print('{:<12} {:>10} {:>10} {:>12}'.format(
        '场景', 'A0基线', 'A3方法', 'Δ(方法-基线)'))
    print('-' * 60)
    idx = {(r['scene'], r['variant']): r for r in eval_rows}
    for s in scenes:
        b, o = idx.get((s, 'A0')), idx.get((s, 'A3'))
        print('{:<12} {:>10} {:>10} {:>12}'.format(
            s,
            fmt(b.get('psnr_in'), 2) if b else 'N/A',
            fmt(o.get('psnr_in'), 2) if o else 'N/A',
            delta(o.get('psnr_in'), b.get('psnr_in'), 2)
            if (b and o) else 'N/A'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
