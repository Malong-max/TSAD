# -*- coding: utf-8 -*-
"""配对显著性分析：A0(基线) vs A3(ours)，论文核心证据的生产脚本

## 为什么必须有这个脚本

审稿人对"局部指标提升"的第一反应是质疑：细长结构本来就是高频区域，
指标天生偏低，你测出的"改善"会不会只是噪声、或者只是高频区域的平凡效应？

回答这个质疑需要两样东西：

1. **显著性检验**：逐视角配对，Wilcoxon 符号秩 + 配对 t 检验，给出 p 值
2. **双重差分（DiD）**：Δ掩膜内 - Δ对照区。对照区是按梯度强度分层匹配
   采样的"同等边缘强度的非细长区域"，所以双重差分把"高频区域天生指标低"
   这个平凡解释直接抵消掉了。这是本方法最关键的一条证据，比单看掩膜内
   提升要有力得多。

## 用法（在项目根目录）

    python src/analyze_pair.py --scenes bicycle
    python src/analyze_pair.py --scenes bicycle truck --out results/pair_stats.md

需要 scipy（做 Wilcoxon）。缺失时自动退化为只给 95% 置信区间，并明确标注
"未做显著性检验"，不会静默跳过。
"""
import os
import sys
import json
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 指标定义：(显示名, JSON 键, 越大越好)
METRICS = [
    ('全局 PSNR',            'psnr_all',    True),
    ('全局 SSIM',            'ssim_all',    True),
    ('全局 LPIPS',           'lpips_all',   False),
    ('掩膜内 PSNR(逐像素)',  'psnr_in_w',   True),
    ('对照区 PSNR(逐像素)',  'psnr_ctrl_w', True),
    ('掩膜外 PSNR(逐像素)',  'psnr_out_w',  True),
    ('掩膜内 SSIM(patch)',   'ssim_in',     True),
    ('对照区 SSIM(patch)',   'ssim_ctrl',   True),
    ('掩膜内 LPIPS(patch)',  'lpips_in',    False),
    ('对照区 LPIPS(patch)',  'lpips_ctrl',  False),
]


def load(exp_dir):
    p = os.path.join(exp_dir, 'eval_masked.json')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def align(a0, a3):
    """按视角名对齐两组结果，返回可配对的 [(row0, row3)]

    必须按名字对齐而不是按顺序：两组虽然测试集相同，但 eval_masked 会
    跳过掩膜为空或全黑的视角，跳过的位置可能不同，按顺序 zip 会错位。
    """
    m3 = {r['name']: r for r in a3['per_view']}
    pairs, skipped = [], []
    for r0 in a0['per_view']:
        r3 = m3.get(r0['name'])
        if r3 is None:
            skipped.append(r0['name'])
            continue
        pairs.append((r0, r3))
    return pairs, skipped


def col(pairs, idx, key):
    vals = []
    for p in pairs:
        v = p[idx].get(key)
        vals.append(np.nan if v is None else float(v))
    return np.array(vals, dtype=float)


def sig_report(d, have_scipy):
    """给定逐视角差值数组，返回显著性描述字符串"""
    n = len(d)
    ok = d[~np.isnan(d)]
    if len(ok) < 3:
        return '样本不足', False
    mu, sd = ok.mean(), ok.std(ddof=1)
    se = sd / np.sqrt(len(ok))
    ci_lo, ci_hi = mu - 1.96 * se, mu + 1.96 * se
    crosses_zero = (ci_lo < 0 < ci_hi)
    if not have_scipy:
        return ('95%CI=[%+.4f,%+.4f]%s (未做检验)'
                % (ci_lo, ci_hi, ' 跨0' if crosses_zero else ''), not crosses_zero)
    from scipy import stats
    try:
        w = stats.wilcoxon(ok)
        wp = float(w.pvalue)
    except Exception:
        wp = float('nan')
    try:
        t = stats.ttest_rel(ok, np.zeros_like(ok))
        tp = float(t.pvalue)
    except Exception:
        tp = float('nan')
    star = ''
    if wp == wp:                      # 非 NaN
        if wp < 0.001:
            star = '***'
        elif wp < 0.01:
            star = '**'
        elif wp < 0.05:
            star = '*'
    return ('wilcoxon p=%.4f%s  t p=%.4f  95%%CI=[%+.4f,%+.4f]'
            % (wp, star, tp, ci_lo, ci_hi), (wp == wp and wp < 0.05))


def analyze_scene(scene, variants=('A0', 'A3'), lines=None, verbose=True):
    """对单个场景做配对分析，返回 dict 结果；lines 非空时追加 Markdown"""
    d0 = os.path.join(ROOT, 'output', '{}_{}'.format(variants[0], scene))
    d3 = os.path.join(ROOT, 'output', '{}_{}'.format(variants[1], scene))
    a0, a3 = load(d0), load(d3)

    if lines is not None:
        lines.append('\n### {} 场景  ({} vs {})\n'.format(scene, *variants))

    if a0 is None or a3 is None:
        msg = '缺 eval_masked.json：{}{}'.format(
            '' if a0 is not None else d0 + ' ',
            '' if a3 is not None else d3)
        print('  [SKIP] ' + msg)
        if lines is not None:
            lines.append('> **未完成**：%s\n' % msg)
        return None

    pairs, skipped = align(a0, a3)
    if not pairs:
        print('  [SKIP] 无可配对视角')
        if lines is not None:
            lines.append('> **无可配对视角**\n')
        return None

    try:
        from scipy import stats          # noqa: F401
        have_scipy = True
    except ImportError:
        have_scipy = False

    out = {'scene': scene, 'n_views': len(pairs), 'skipped': skipped,
           'scipy': have_scipy, 'metrics': {}}

    if verbose:
        print('\n' + '=' * 100)
        print('{} 场景  n={} 个配对视角   {} vs {}{}'.format(
            scene, len(pairs), variants[0], variants[1],
            '' if have_scipy else '   [scipy 缺失，仅给置信区间]'))
        print('=' * 100)
        print('%-24s %10s %10s %10s %10s  %s'
              % ('指标', variants[0], variants[1], 'Δ均值', 'Δ标准差', '显著性'))
        print('-' * 118)

    if lines is not None:
        lines.append('| 指标 | {} | {} | Δ | 显著性 |'.format(*variants))
        lines.append('|---|---|---|---|---|')

    for label, key, higher in METRICS:
        v0, v3 = col(pairs, 0, key), col(pairs, 1, key)
        if np.all(np.isnan(v0)) or np.all(np.isnan(v3)):
            continue
        d = v3 - v0
        rep, is_sig = sig_report(d, have_scipy)
        out['metrics'][key] = {
            'label': label, 'higher_better': higher,
            'base': float(np.nanmean(v0)), 'ours': float(np.nanmean(v3)),
            'delta': float(np.nanmean(d)),
            'delta_std': float(np.nanstd(d, ddof=1)),
            'significant': bool(is_sig), 'report': rep,
        }
        if verbose:
            print('%-24s %10.4f %10.4f %+10.4f %10.4f  %s'
                  % (label, np.nanmean(v0), np.nanmean(v3),
                     np.nanmean(d), np.nanstd(d, ddof=1), rep))
        if lines is not None:
            arrow = '↑' if higher else '↓'
            good = (np.nanmean(d) > 0) if higher else (np.nanmean(d) < 0)
            mark = ' ✅' if (is_sig and good) else (' ⚠️' if is_sig else '')
            lines.append('| {}{} | {:.4f} | {:.4f} | {:+.4f} | {}{} |'.format(
                label, arrow, np.nanmean(v0), np.nanmean(v3),
                np.nanmean(d), rep, mark))

    # ---- 双重差分：论文最关键的证据 ----
    # Δ掩膜内 - Δ对照区。对照区是梯度强度匹配的"同等边缘强度非细长区域"，
    # 相减之后"高频区域天生指标低"这个平凡解释被抵消，剩下的就是方法
    # 真正针对细长结构带来的净收益。
    did = {}
    if verbose:
        print('\n' + '-' * 100)
        print('双重差分 (DiD)：Δ掩膜内 - Δ对照区，抵消"高频区域天生指标低"')
        print('-' * 100)
    if lines is not None:
        lines.append('\n**双重差分（核心证据）**\n')
        lines.append('| 口径 | Δ掩膜内 | Δ对照区 | 双重差分 | 显著性 | 获益视角 |')
        lines.append('|---|---|---|---|---|---|')

    for tag, kin, kctrl in [('逐像素', 'psnr_in_w', 'psnr_ctrl_w'),
                            ('patch', 'psnr_in', 'psnr_ctrl')]:
        d_in = col(pairs, 1, kin) - col(pairs, 0, kin)
        d_ct = col(pairs, 1, kctrl) - col(pairs, 0, kctrl)
        dd = d_in - d_ct
        rep, is_sig = sig_report(dd, have_scipy)
        win = int(np.nansum(dd > 0))
        tot = int(np.sum(~np.isnan(dd)))
        did[tag] = {'d_in': float(np.nanmean(d_in)),
                    'd_ctrl': float(np.nanmean(d_ct)),
                    'did': float(np.nanmean(dd)),
                    'significant': bool(is_sig), 'report': rep,
                    'win': win, 'total': tot,
                    'win_frac': (win / tot) if tot else None}
        if verbose:
            print('  %-8s Δ掩膜内 %+.4f   Δ对照区 %+.4f   DiD %+.4f   %s'
                  % (tag, np.nanmean(d_in), np.nanmean(d_ct),
                     np.nanmean(dd), rep))
            print('           掩膜内改善优于对照区的视角: %d/%d (%.1f%%)'
                  % (win, tot, 100.0 * win / tot if tot else 0))
        if lines is not None:
            lines.append('| {} | {:+.4f} | {:+.4f} | **{:+.4f}** | {} | {}/{} ({:.0f}%) |'
                         .format(tag, np.nanmean(d_in), np.nanmean(d_ct),
                                 np.nanmean(dd), rep, win, tot,
                                 100.0 * win / tot if tot else 0))

    out['did'] = did
    # 保留逐视角差值序列，供跨场景池化检验使用。
    # 池化必须在"逐视角差值"层面做，不能用各场景的均值再合并 ——
    # 那样会丢掉方差信息，p 值会假性变小。
    out['deltas'] = {key: (col(pairs, 1, key) - col(pairs, 0, key)).tolist()
                     for _, key, _ in METRICS}
    out['did_deltas'] = {}
    for tag, kin, kctrl in [('逐像素', 'psnr_in_w', 'psnr_ctrl_w'),
                            ('patch', 'psnr_in', 'psnr_ctrl')]:
        d_in = col(pairs, 1, kin) - col(pairs, 0, kin)
        d_ct = col(pairs, 1, kctrl) - col(pairs, 0, kctrl)
        out['did_deltas'][tag] = (d_in - d_ct).tolist()
    out['view_names'] = [p[0].get('name') for p in pairs]

    # ---- 结论提示 ----
    dp = out['metrics'].get('psnr_all')
    if dp is not None and verbose:
        print('\n  全局 PSNR 变化 %+.4f dB (%s)'
              % (dp['delta'], '显著' if dp['significant'] else '不显著'))
        if dp['delta'] < -0.05:
            print('  ⚠️ 全局 PSNR 下降：方法存在"以全局换局部"的代价，'
                  '论文需诚实报告并解释')
        didw = did.get('逐像素') or {}
        if didw.get('did') is not None and didw['did'] > 0 and didw.get('significant'):
            print('  ✅ 双重差分显著为正：方法确实针对性改善了细长结构，'
                  '这是可写进论文的核心证据')

    return out


def _sig(arr, have_scipy):
    """对一个差值样本做检验，返回汇总 dict"""
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 3:
        return {'mean': float('nan'), 'n': int(arr.size),
                'report': '样本不足(n=%d)' % arr.size, 'significant': False}
    rep, is_sig = sig_report(arr, have_scipy)
    return {'mean': float(arr.mean()), 'n': int(arr.size),
            'report': rep, 'significant': bool(is_sig)}


def _extract_p(report):
    """从 sig_report 的文本里取出 wilcoxon 与 t 的 p 值"""
    import re
    pw = pt = None
    m = re.search(r'wilcoxon p=([0-9.]+)', report)
    if m:
        try:
            pw = float(m.group(1))
        except ValueError:
            pass
    m = re.search(r't p=([0-9.]+)', report)
    if m:
        try:
            pt = float(m.group(1))
        except ValueError:
            pass
    return pw, pt


def _is_sig_any(d):
    """判定显著：wilcoxon 或配对 t 任一 p<0.05 即算。

    必须同时看 t：Wilcoxon 符号秩在 n<=5 时最小可能 p 值就是 2/2^n
    （n=5 -> 0.0625），**数学上不可能** <0.05。scene-mean 的 n 等于场景数，
    场景少于 6 个时 Wilcoxon 永远无法显著，若只看它就会把真实效应误判为
    "证据不足"。配对 t 在正态近似下不受此限制，可作为补充判据。
    """
    if d.get('significant'):
        return True
    pw, pt = _extract_p(d.get('report', ''))
    return bool(pt is not None and pt < 0.05)


def _verdict(pm, sm, higher):
    """综合 pooled 与 scene-mean 的显著性与方向给判定"""
    good_p = _is_sig_any(pm) and ((pm['mean'] > 0) == higher)
    good_s = _is_sig_any(sm) and ((sm['mean'] > 0) == higher)
    bad_p = _is_sig_any(pm) and ((pm['mean'] > 0) != higher)
    bad_s = _is_sig_any(sm) and ((sm['mean'] > 0) != higher)
    if good_p and good_s:
        return '强证据：两种合并均显著改善'
    if bad_p and bad_s:
        return '强负面：两种合并均显著变差'
    if good_p or good_s:
        return '部分支持：仅 %s 显著' % ('pooled' if good_p else 'scene-mean')
    if bad_p or bad_s:
        return '部分负面：仅 %s 显著' % ('pooled' if bad_p else 'scene-mean')
    return '不显著'


# Wilcoxon 符号秩检验在 n 个样本时的最小可能 p 值 = 2 / 2^n
# n<=5 时该值 >= 0.0625，永远无法达到 0.05 显著性水平
WILCOXON_MIN_P = {n: 2.0 / (2 ** n) for n in range(2, 9)}


def pooled_analysis(all_out, variants, lines=None, verbose=True):
    """跨场景池化检验。

    为什么需要：单场景只有 25 个测试视角，n=25 检不出 0.15 dB 量级的效应。
    bicycle 上 A5 掩膜内比 A6 高 0.1463 dB，p=0.0802 属边缘，很可能是功效
    不足而非效应不存在。多场景合并后 n 可达上百，若效应方向一致，p 值会
    明显下降 —— 这是把"边缘结果"变成"可用结论"的正规做法。

    必须给两种合并方式，因为审稿人会质疑单场景主导：
      pooled      所有场景的逐视角差值拼成一个大样本。功效最高，但视角多的
                  场景权重更大，可能被单个场景主导。
      scene-mean  先算每场景均值再对场景检验（n=场景数）。场景等权，更保守，
                  能说明效应可跨场景推广。
    两者都显著才算强证据；只有 pooled 显著要谨慎解读。

    池化必须在"逐视角差值"层面做，不能用各场景均值再合并成 pooled ——
    那样会丢掉场景内方差，p 值假性变小。
    """
    if len(all_out) < 2:
        if verbose:
            print('\n[池化] 只有 %d 个场景，池化无意义（至少需 2 个）'
                  % len(all_out))
        return None
    try:
        from scipy import stats          # noqa: F401
        have_scipy = True
    except ImportError:
        have_scipy = False

    names = [o['scene'] for o in all_out]
    res = {'n_scenes': len(all_out), 'scenes': names,
           'scipy': have_scipy, 'metrics': {}, 'did': {}}

    # Wilcoxon 符号秩在 n 个样本时最小可能 p = 2/2^n。n<=5 时该值 >=0.0625，
    # 数学上**不可能** <0.05 —— 此时 scene-mean 的 wilcoxon 永远"不显著"，
    # 与效应大小无关。必须显式提示，否则会把真实效应误读成证据不足。
    n_sc = len(all_out)
    wmin = WILCOXON_MIN_P.get(n_sc)
    wilcoxon_blind = (wmin is not None and wmin >= 0.05)
    res['wilcoxon_blind_at_scene_mean'] = bool(wilcoxon_blind)
    res['wilcoxon_min_p'] = wmin

    if verbose:
        print('\n' + '=' * 112)
        print('跨场景池化检验  场景数=%d (%s)   %s vs %s%s'
              % (len(all_out), ', '.join(names), variants[0], variants[1],
                 '' if have_scipy else '   [scipy 缺失，仅给置信区间]'))
        print('=' * 112)
        if wilcoxon_blind:
            print('  ⚠️ 场景数 n=%d 时，Wilcoxon 符号秩检验的最小可能 p 值 = '
                  '2/2^%d = %.4f' % (n_sc, n_sc, wmin))
            print('     该值 >= 0.05，意味着 scene-mean 的 wilcoxon **不可能**'
                  '显著，与效应大小无关。')
            print('     此时 scene-mean 请改看配对 t 检验的 p 值（下方 '
                  '"t p=" 部分）；pooled 的 n 是视角总数，不受此限制。')
    if lines is not None:
        lines.append('\n## 跨场景池化检验\n')
        lines.append('场景数 **%d**（%s）。两种合并方式互相印证：\n'
                     % (len(all_out), ', '.join(names)))
        lines.append('- **pooled**：所有场景逐视角差值拼成大样本，功效最高，'
                     '但视角多的场景权重更大。')
        lines.append('- **scene-mean**：先算每场景均值再检验，场景等权，'
                     '更保守、更能说明可推广性。\n')
        if wilcoxon_blind:
            lines.append('> ⚠️ **统计提示**：场景数 n=%d 时 Wilcoxon 符号秩的'
                         '最小可能 p 值为 2/2^%d = %.4f ≥ 0.05，因此 '
                         'scene-mean 的 wilcoxon **在数学上不可能显著**，与效应'
                         '大小无关。此时 scene-mean 应改看配对 t 检验的 p 值；'
                         'pooled 的 n 为视角总数，不受此限制。\n'
                         % (n_sc, n_sc, wmin))
        lines.append('两者都显著才算强证据；只有 pooled 显著需谨慎解读'
                     '（可能被单场景主导）。\n')

    def emit(title, getter, higher, store, tag):
        pooled_parts, scene_means = [], []
        for o in all_out:
            v = getter(o)
            if v is None:
                continue
            arr = np.asarray(v, dtype=float)
            arr = arr[~np.isnan(arr)]
            if arr.size == 0:
                continue
            pooled_parts.append(arr)
            scene_means.append(arr.mean())
        if not pooled_parts:
            return
        pm = _sig(np.concatenate(pooled_parts), have_scipy)
        sm = _sig(np.array(scene_means), have_scipy)
        verdict = _verdict(pm, sm, higher)
        store[tag] = {'label': title, 'higher_better': higher,
                      'pooled': pm, 'scene_mean': sm,
                      'scene_deltas': [float(x) for x in scene_means],
                      'verdict': verdict}
        if verbose:
            print('%-24s n=%-5d %+9.4f %-10s n=%-3d %+9.4f %-10s %s'
                  % (title, pm['n'], pm['mean'],
                     pm['report'].split('  ')[0], sm['n'], sm['mean'],
                     sm['report'].split('  ')[0], verdict))
        if lines is not None:
            lines.append('| {}{} | {} | {:+.4f} | {} | {} | {:+.4f} | {} | {} |'
                         .format(title, '↑' if higher else '↓',
                                 pm['n'], pm['mean'], pm['report'],
                                 sm['n'], sm['mean'], sm['report'], verdict))

    if lines is not None:
        lines.append('| 指标 | pooled n | pooled Δ | pooled 显著性 | '
                     '场景数 | scene-mean Δ | scene-mean 显著性 | 判定 |')
        lines.append('|---|---|---|---|---|---|---|---|')

    if verbose:
        print('%-24s %-7s %-9s %-10s %-5s %-9s %-10s %s'
              % ('指标', 'n', 'Δ', 'pooled', 'n', 'Δ', 'scene', '判定'))
        print('-' * 112)

    for label, key, higher in METRICS:
        emit(label, lambda o, k=key: (o.get('deltas') or {}).get(k),
             higher, res['metrics'], key)

    if verbose:
        print('\n' + '-' * 112)
        print('双重差分（DiD）池化：抵消"高频区域天生指标低"')
        print('-' * 112)
    if lines is not None:
        lines.append('\n**双重差分（DiD）池化**\n')
        lines.append('| 口径 | pooled n | pooled Δ | pooled 显著性 | '
                     '场景数 | scene-mean Δ | scene-mean 显著性 | 判定 |')
        lines.append('|---|---|---|---|---|---|---|---|')

    for tag in ('逐像素', 'patch'):
        emit('DiD ' + tag,
             lambda o, t=tag: (o.get('did_deltas') or {}).get(t),
             True, res['did'], tag)

    # 一致性检查：各场景效应方向是否一致（比 p 值更能说明可推广性）
    if verbose:
        print('\n' + '-' * 112)
        print('各场景效应方向一致性（比 p 值更能说明可推广性）')
        print('-' * 112)
    consistency = {}
    for tag in ('psnr_all', 'psnr_in_w', 'lpips_all'):
        if tag not in res['metrics']:
            continue
        sd = res['metrics'][tag]['scene_deltas']
        higher = res['metrics'][tag]['higher_better']
        good = sum(1 for x in sd if (x > 0) == higher)
        consistency[tag] = {'n_good': good, 'n_total': len(sd)}
        if verbose:
            print('  %-24s %d/%d 个场景朝改善方向 (%s)'
                  % (res['metrics'][tag]['label'], good, len(sd),
                     ', '.join('%+.3f' % x for x in sd)))
    res['consistency'] = consistency

    if lines is not None and consistency:
        lines.append('\n**各场景效应方向一致性**\n')
        lines.append('| 指标 | 朝改善方向的场景数 | 各场景 Δ |')
        lines.append('|---|---|---|')
        for tag, c in consistency.items():
            if tag in res['metrics']:
                lines.append('| {} | {}/{} | {} |'.format(
                    res['metrics'][tag]['label'], c['n_good'], c['n_total'],
                    ', '.join('%+.4f' % x
                              for x in res['metrics'][tag]['scene_deltas'])))
    return res


def main():
    ap = argparse.ArgumentParser(description='配对显著性分析')
    ap.add_argument('--scenes', nargs='+', default=['bicycle'])
    ap.add_argument('--variants', nargs=2, default=['A0', 'A5'],
                    help='对比的两个实验组，默认 A0 vs A5')
    ap.add_argument('--out', default='results/pair_stats.md')
    ap.add_argument('--no-pooled', action='store_true',
                    help='关闭跨场景池化检验（默认在场景数>=2 时自动执行）')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    lines = ['# 配对显著性分析\n',
             '对比：**{}（基线）** vs **{}（ours）**\n'.format(*args.variants),
             '核心证据是双重差分（DiD）= Δ掩膜内 − Δ对照区。对照区按梯度强度',
             '分层匹配采样，因此 DiD 抵消了"高频区域天生指标低"这一平凡解释。\n',
             '显著性标记：`***` p<0.001，`**` p<0.01，`*` p<0.05（Wilcoxon 符号秩）。\n']

    all_out = []
    for s in args.scenes:
        r = analyze_scene(s, tuple(args.variants), lines,
                          verbose=not args.quiet)
        if r is not None:
            all_out.append(r)

    if not args.quiet and not all_out:
        print('\n没有任何场景完成了配对分析。')

    pooled = None
    if not args.no_pooled and len(all_out) >= 2:
        pooled = pooled_analysis(all_out, tuple(args.variants), lines,
                                 verbose=not args.quiet)

    if args.out:
        out = os.path.join(ROOT, args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print('\n\nMarkdown -> {}'.format(out))
        j = out.rsplit('.', 1)[0] + '.json'
        with open(j, 'w', encoding='utf-8') as f:
            json.dump({'per_scene': all_out, 'pooled': pooled},
                      f, ensure_ascii=False, indent=2)
        print('JSON     -> {}'.format(j))
    return 0


if __name__ == '__main__':
    sys.exit(main())
