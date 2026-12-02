# -*- coding: utf-8 -*-
"""全场景分辨率与代码版本审计：一次性判定哪些数据可用、哪些要重评、哪些要重训

## 为什么需要它

verify_eval.py / reeval_pair.py 都是**成对**检查（一次两个组）。但 CSV 的
resolution 列显示错配是**跨组、跨场景**的：

    bicycle  A0=2   A3=-1  A4=-1  A5=2
    garden   A0=-1  A5=-1
    kitchen  A0=-1  A5=2
    truck    A0=2   A3=2   A5=-1

成对检查只能发现你正好去比的那一对。A0 vs A5 在 bicycle 上是一致的
（都为 2），所以之前那次校验"通过"了 —— 但同场景的 A3/A4 是 -1，
于是"A3 崩坏 -1.99 dB"这个结论本身就可能是分辨率假象。

本脚本按**场景**聚合全部组，一次看清，并给出每个场景的处置命令。

## 它检查三件事

1. 训练分辨率（cfg_args）在组间是否一致 —— 不一致则必须重训，重评测救不了
2. 评测分辨率（eval_masked.json -> config）在组间是否一致、是否等于训练分辨率
3. patch 级 LPIPS 是否被旧代码放大 —— lpipsPyTorch 对 batch 维求和而非求均值，
   eval_masked.py:156-160 已修（除以 n_patch）。修复前跑出的 patch LPIPS
   会是真值的 ~64 倍（如 truck A0 的 3.4077，真值约 0.053）。
   同场景内新旧代码混用时，LPIPS 对比完全失效，且方向可能反转。

第 3 项是代码版本偏斜，与分辨率错配是两类独立的错误，但都会造出假增益。

用法:
    python src/audit_resolution.py                     # 审计 output 下全部场景
    python src/audit_resolution.py --scenes bicycle truck
    python src/audit_resolution.py --json results/audit.json
"""

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# patch LPIPS 的合理上界。lpipsPyTorch(vgg) 单图输出通常 < 1；
# 超过 1 几乎只能是 batch 求和没除回去（旧代码）。留足余量取 1.0。
LPIPS_SANITY_MAX = 1.0


def read_train_cfg(model_path):
    """从模型目录的 cfg_args 读取训练时的 images / resolution。

    逐字复制自 eval_masked.py:408 —— 那份实现已在远程验证过能正确解析
    `Namespace(images='images_4', resolution=2, ...)`。此前 verify_eval.py
    自己写了一版直接 eval('images=..., resolution=...')，必然 SyntaxError
    并被静默转成"缺失"，把训练分辨率这个关键信息藏掉了。不要再各写一版。
    """
    p = os.path.join(model_path, 'cfg_args')
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding='utf-8') as f:
            raw = f.read().strip()
    except Exception:
        return {}
    body = raw
    if body.startswith('Namespace(') and body.endswith(')'):
        body = body[len('Namespace('):-1]
    import ast
    try:
        node = ast.parse('dict(%s)' % body, mode='eval')
        # globals 必须提供 dict，否则空 __builtins__ 会 NameError
        return dict(eval(compile(ast.fix_missing_locations(node),
                                 '<cfg>', 'eval'),
                         {'__builtins__': {'dict': dict}}, {}))
    except Exception:
        return {'__parse_error__': raw[:200]}


def read_eval_cfg(model_path):
    """读 eval_masked.json 的 config 段与关键指标"""
    p = os.path.join(model_path, 'eval_masked.json')
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        return {'__parse_error__': str(e)}
    cfg = d.get('config') or {}
    agg = d.get('agg') or {}
    return {
        'resolution': cfg.get('resolution'),
        'images': cfg.get('images'),
        'render_hw': cfg.get('render_hw'),
        'lpips_in': agg.get('lpips_in'),
        'lpips_all': agg.get('lpips_all'),
        'psnr_all': agg.get('psnr_all'),
        'n_patch': cfg.get('n_patch'),
    }


def discover(output_dir):
    """扫 output/ 下所有 <变体>_<场景> 目录，按场景聚合"""
    scenes = {}
    for d in sorted(glob.glob(os.path.join(output_dir, '*'))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        m = re.match(r'^(A\d+)_(.+)$', name)
        if not m:
            continue
        variant, scene = m.group(1), m.group(2)
        scenes.setdefault(scene, []).append((variant, d))
    for s in scenes:
        scenes[s].sort()
    return scenes


def hw_pixels(hw):
    if not hw or len(hw) != 2:
        return None
    return int(hw[0]) * int(hw[1])


def audit_scene(scene, entries):
    """审计单个场景，返回 (行数据, 裁决, 命令建议)"""
    rows = []
    for variant, path in entries:
        tr = read_train_cfg(path)
        ev = read_eval_cfg(path)
        rows.append({
            'variant': variant,
            'path': path,
            'train_images': tr.get('images'),
            'train_res': tr.get('resolution'),
            'train_err': tr.get('__parse_error__'),
            'has_ckpt': os.path.exists(os.path.join(
                path, 'point_cloud', 'iteration_30000', 'point_cloud.ply')),
            'eval': ev,
        })

    problems = []
    # --- 1. 训练分辨率一致性 ---
    #
    # A6 必须与核心组分开判定：它不在 run_experiments.py 的变体表里（要
    # 迭代搜索阈值匹配预算），那条重训命令覆盖不到它。若把 A6 混进同一个
    # 一致性判定，就会出现死循环 —— A0/A3/A5 已重训到 r=2、A6 仍是 r=-1，
    # 场景永远判 RETRAIN，而它给出的修复命令永远修不好 A6，重训多少次都
    # 不变（truck 实测踩过，用户据此反复重训了一整夜）。
    core = [r for r in rows if not r['variant'].startswith('A6')]
    aux = [r for r in rows if r['variant'].startswith('A6')]
    core_res = set(r['train_res'] for r in core if r['train_res'] is not None)
    if len(core_res) > 1:
        problems.append('核心组训练分辨率不一致 %s —— 必须重训，重评测救不了'
                        % sorted(core_res))

    # 以核心组的多数派分辨率为共识基准
    consensus = None
    if core_res:
        vals = [r['train_res'] for r in core if r['train_res'] is not None]
        consensus = max(core_res, key=vals.count)
    for r in rows:
        r['need_retrain'] = bool(
            consensus is not None and r['train_res'] is not None
            and r['train_res'] != consensus)

    for r in aux:
        if r['need_retrain']:
            problems.append(
                '%s 训练分辨率=%s，与核心组(%s)不一致 —— 是核心组重训前的'
                '遗留，必须加 --force 单独重跑 A6（run_experiments 不认 A6，'
                '重训命令覆盖不到它）'
                % (r['variant'], r['train_res'], consensus))

    train_unknown = [r['variant'] for r in rows if r['train_res'] is None]
    if train_unknown and len(core_res) <= 1:
        problems.append('%s 无可用 cfg_args，训练分辨率未知'
                        % ','.join(train_unknown))
    for r in rows:
        if r['train_err']:
            problems.append('%s cfg_args 解析失败: %s'
                            % (r['variant'], r['train_err'][:60]))

    # --- 2. 评测分辨率一致性 ---
    with_eval = [r for r in rows if r['eval'] and 'resolution' in r['eval']]
    eval_res = set(r['eval']['resolution'] for r in with_eval
                   if r['eval']['resolution'] is not None)
    if len(eval_res) > 1:
        detail = ', '.join('%s=%s' % (r['variant'], r['eval']['resolution'])
                           for r in with_eval)
        problems.append('评测分辨率不一致（%s）—— 组间指标不可比' % detail)

    # 逐组比"自己的评测分辨率"与"自己的训练分辨率"：评测必须与训练同口径，
    # 否则该组的指标本身就失真（本项目实测过 6 dB 的假象）。逐组比集合比
    # 更能定位是哪一组错配。
    for r in with_eval:
        er, tr = r['eval']['resolution'], r['train_res']
        if tr is not None and er is not None and str(er) != str(tr):
            problems.append('%s 评测分辨率=%s 但训练分辨率=%s —— '
                            '评测与训练口径不符' % (r['variant'], er, tr))
    # 组级：评测分辨率应等于核心组的共识训练分辨率
    if consensus is not None and eval_res and \
            eval_res != {consensus}:
        problems.append('评测分辨率 %s != 核心组训练分辨率 %s'
                        % (sorted(eval_res), consensus))

    # --- 3. patch LPIPS 代码版本偏斜 ---
    inflated = []
    for r in with_eval:
        li = r['eval'].get('lpips_in')
        if li is not None and li > LPIPS_SANITY_MAX:
            inflated.append((r['variant'], li))
    if inflated:
        detail = ', '.join('%s=%.4f' % (v, x) for v, x in inflated)
        problems.append('patch LPIPS 越界（%s）—— 旧代码未除以 n_patch，'
                        '真值约为其 1/%s' % (detail, rows[0]['eval'].get(
                            'n_patch') or '?'))
    # 同场景内新旧混用：有的越界有的正常 => LPIPS 对比失效
    normal = [r['variant'] for r in with_eval
              if r['eval'].get('lpips_in') is not None
              and r['eval']['lpips_in'] <= LPIPS_SANITY_MAX]
    if inflated and normal:
        problems.append('%s（旧代码）与 %s（新代码）混用 —— 该场景 LPIPS '
                        '对比完全失效，方向可能反转'
                        % (','.join(v for v, _ in inflated), ','.join(normal)))

    # --- 裁决 ---
    # 核心组分辨率不一致 => 必须重训；只有 A6 落后 => 补跑 A6 即可，
    # 两者给出的修复命令完全不同，混为一谈就会让人白重训一整夜。
    core_bad = any('核心组训练分辨率不一致' in p for p in problems)
    a6_bad = any('单独重跑 A6' in p for p in problems)
    if core_bad:
        verdict = 'RETRAIN'
    elif a6_bad:
        verdict = 'A6_RETRAIN'
    elif not with_eval:
        verdict = 'NO_EVAL'
    elif problems:
        verdict = 'REEVAL'
    else:
        verdict = 'OK'

    return rows, problems, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenes', nargs='*', default=None,
                    help='只审计这些场景（默认 output 下全部）')
    ap.add_argument('--output-dir', default=os.path.join(ROOT, 'output'))
    ap.add_argument('--json', default=None, help='把结果另存为 JSON')
    args = ap.parse_args()

    scenes = discover(args.output_dir)
    if not scenes:
        print('在 %s 下没找到 <变体>_<场景> 目录' % args.output_dir)
        return 1
    if args.scenes:
        unknown = [s for s in args.scenes if s not in scenes]
        if unknown:
            print('未知场景: %s（可用: %s）'
                  % (','.join(unknown), ', '.join(sorted(scenes))))
            return 1
        scenes = {s: scenes[s] for s in args.scenes}

    report = {}
    tally = {'OK': [], 'REEVAL': [], 'RETRAIN': [], 'A6_RETRAIN': [],
             'NO_EVAL': []}

    for scene in sorted(scenes):
        rows, problems, verdict = audit_scene(scene, scenes[scene])
        tally[verdict].append(scene)
        report[scene] = {'verdict': verdict, 'problems': problems,
                         'rows': [{k: v for k, v in r.items() if k != 'path'}
                                  for r in rows]}

        print('=' * 78)
        print('场景 %s   裁决: %s' % (scene, verdict))
        print('=' * 78)
        print('  %-4s %-8s %-8s %-16s %-10s %s'
              % ('组', '训练r', '评测r', 'render_hw', 'ckpt', 'patch_LPIPS'))
        for r in rows:
            ev = r['eval'] or {}
            hw = ev.get('render_hw')
            px = hw_pixels(hw)
            tr = r['train_res']
            # 落后于共识分辨率的组直接标出来，免得还要翻到处置建议才知道
            # 是哪一组在拖后腿（truck 那次就是 A6=-1 而核心组已 =2）。
            tr_txt = ('%s*' % tr if tr is not None else '?')
            print('  %-4s %-8s %-8s %-16s %-10s %s' % (
                r['variant'],
                tr_txt,
                ev.get('resolution', '无eval') if ev else '无eval',
                ('%s (%.1f万)' % (hw, px / 1e4)) if px else '-',
                '有' if r['has_ckpt'] else '缺失',
                ('%.4f' % ev['lpips_in']) if ev.get('lpips_in') is not None
                else '-'))
        if any(r.get('need_retrain') for r in rows):
            print('  (* = 训练分辨率落后于本场景多数组，需重训)')
        if problems:
            print('  问题:')
            for p in problems:
                print('    - %s' % p)
        print()

    # --- 汇总与命令 ---
    print('#' * 78)
    print('# 处置建议')
    print('#' * 78)
    for verdict, label in [
            ('OK', '数据可用，可直接进论文'),
            ('REEVAL', '只需重跑评测（分钟级，不用重训）'),
            ('RETRAIN', '核心组训练分辨率不一致，必须重训'),
            ('A6_RETRAIN', '核心组已一致，只有 A6 是重训前的遗留'),
            ('NO_EVAL', '尚无评测结果')]:
        if tally[verdict]:
            print('\n[%s] %s' % (verdict, label))
            for s in tally[verdict]:
                vs = ','.join(r['variant'] for r in report[s]['rows'])
                print('    %s (%s)' % (s, vs))
            if verdict == 'REEVAL':
                print('    修复（reeval_pair 一次只比两组，按 A0 与每组配对）:')
                for s in tally[verdict]:
                    rows = report[s]['rows']
                    variants = [r['variant'] for r in rows]
                    no_ckpt = [r['variant'] for r in rows if not r['has_ckpt']]
                    if 'A0' not in variants:
                        print('      # %s 无 A0 基线，先补 A0 再对比' % s)
                        continue
                    for v in variants:
                        if v == 'A0':
                            continue
                        if v in no_ckpt:
                            print('      # %s 的 %s 无 checkpoint，无法评测'
                                  '（需先重训）' % (s, v))
                            continue
                        print('      python src\\reeval_pair.py --scenes %s '
                              '--variants A0 %s' % (s, v))
                    if no_ckpt:
                        print('      # 注意: %s 的 %s 缺 checkpoint，'
                              '评测前先确认模型还在' % (s, ','.join(no_ckpt)))
            elif verdict == 'RETRAIN':
                print('    修复（同一 res-scale 重训核心组 + 重评）:')
                for s in tally[verdict]:
                    rows = report[s]['rows']
                    # 只列真正偏离共识分辨率的组，已全部一致的不要重训
                    need = [r['variant'] for r in rows
                            if r.get('need_retrain')
                            and not r['variant'].startswith('A6')]
                    if need:
                        print('      python src\\run_experiments.py '
                              '--scenes %s --variants %s --res-scale 2 '
                              '--data-device cpu --force'
                              % (s, ' '.join(need)))
                    # A6 走独立脚本，且必须在 A5 重训完之后：它读 A5 的点云
                    # 定目标预算、读 A5 的 cfg_args 继承分辨率。顺序错了
                    # 匹配的就是旧预算，对照失去意义。
                    if any(r['variant'].startswith('A6') for r in rows):
                        print('      :: A6 走独立脚本，且必须在 A5 重训完之后'
                              '（读 A5 点云定预算、读 cfg_args 继承分辨率）')
                        print('      python src\\run_a6.py --scenes %s --plan'
                              % s)
                        print('      python src\\run_a6.py --scenes %s '
                              '--threshold <plan给的阈值> --eval --force '
                              '--data-device cpu' % s)
            elif verdict == 'A6_RETRAIN':
                # 最常见的场景：核心组已重训到同一分辨率，A6 还是旧的。
                # 此时 run_experiments 的修复命令覆盖不到 A6（它不认 A6），
                # 必须显式 --force，否则 run_a6 会因"已有点云"短路返回旧
                # 点数，二分搜索拿旧点数比新目标、恒判偏多、阈值一路涨却
                # 永远匹配不上，且每轮都没真正训练。
                print('    修复（只需补跑 A6，核心组不用动）:')
                for s in tally[verdict]:
                    print('      python src\\run_a6.py --scenes %s --plan' % s)
                    print('      python src\\run_a6.py --scenes %s '
                          '--threshold <plan给的阈值> --eval --force '
                          '--data-device cpu' % s)
                    print('      :: --force 必须加：A6_%s 已有旧点云，不加'
                          '会直接复用、不会重训' % s)

    if args.json:
        p = args.json if os.path.isabs(args.json) else os.path.join(ROOT, args.json)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(report, open(p, 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=2)
        print('\nJSON -> %s' % p)

    # 有任何非 OK 场景就以非零退出，便于当批量脚本的前置闸门。
    # A6_RETRAIN 必须算进去：此时核心组数据虽已一致，但 A6 的对照结果
    # 仍是旧分辨率下训的，直接进论文就是错配数据。
    clean = not (tally['REEVAL'] or tally['RETRAIN'] or tally['A6_RETRAIN'])
    return 0 if clean else 1


if __name__ == '__main__':
    sys.exit(main())
