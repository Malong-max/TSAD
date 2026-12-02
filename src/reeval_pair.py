# -*- coding: utf-8 -*-
"""修复评测分辨率错配：两组用同一口径重跑评测，再重算配对分析

## 为什么需要它

kitchen 的 A0 vs A5 曾出现这样的错配：

    A0 评测 resolution=-1  render_hw=[1039,1558]   (161.8 万像素)
    A5 评测 resolution=2   render_hw=[520,779]     (40.5 万像素)

像素量差 4 倍。低分辨率评测天然占便宜（降采样抹平高频误差），方向正好
虚增 A5 的增益，于是算出 PSNR +1.17 dB、LPIPS 降 53% 这种好得不真实的
结果，而 analyze_pair.py 全程不报错——它只按视角名对齐 per_view，从不
校验两组评测配置是否一致。

## 它做什么

1. 读两组 cfg_args，取出**训练分辨率**。评测必须用训练时的分辨率，
   否则指标失真（本项目实测过 6 dB 的假象）。
2. 若两组训练分辨率不同 -> 停手并报告：这种情况光重跑评测救不了，
   必须重训其中一组，让两组训练口径一致。
3. 若一致 -> 用同一 -i / -r 重跑两组 eval_masked.py，写回各自的
   eval_masked.json（覆盖旧的错配结果）。
4. 重跑 analyze_pair.py，输出到带场景名的新文件，**不覆盖**
   results/pair_stats.*（那对文件此前被误覆盖过一次）。
5. 最后调 verify_eval.py 复核，确认这次真的通过了。

不训练、不改任何模型权重，只重跑评测与分析。

## 用法

    python src\\reeval_pair.py --scenes kitchen --variants A0 A5
    python src\\reeval_pair.py --scenes bicycle kitchen --variants A0 A5
    python src\\reeval_pair.py --scenes kitchen --variants A0 A5 --dry-run
    python src\\reeval_pair.py --scenes kitchen --variants A0 A5 --resolution 2

--resolution N 可强制指定评测分辨率（覆盖从 cfg_args 读到的值）。
只在明确知道两组训练都是该分辨率、而 cfg_args 不可信时才用。
"""
import os
import sys
import json
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# 场景 -> (数据源, images 子目录, 掩膜目录)。与 run_experiments.SCENES 保持一致。
SCENES = {
    'bicycle': dict(src='data/m360/bicycle', images='images_4',
                    masks='results/masks/bicycle'),
    'garden':  dict(src='data/m360/garden',  images='images_4',
                    masks='results/masks/garden'),
    'kitchen': dict(src='data/m360/kitchen', images='images_2',
                    masks='results/masks/kitchen'),
    'room':    dict(src='data/m360/room',    images='images_2',
                    masks='results/masks/room'),
    'truck':   dict(src='data/tandt/truck',  images=None,
                    masks='results/masks/truck'),
    'counter': dict(src='data/m360/counter', images='images_2',
                    masks='results/masks/counter'),
    'bonsai':  dict(src='data/m360/bonsai',  images='images_2',
                    masks='results/masks/bonsai'),
}

PY = sys.executable


def _utf8_env():
    """子进程统一 UTF-8，否则中文日志在 GBK 控制台会写成乱码"""
    e = dict(os.environ)
    e['PYTHONIOENCODING'] = 'utf-8'
    e['PYTHONUTF8'] = '1'
    return e


def read_cfg_args(exp_dir):
    """读 cfg_args。与 eval_masked.read_train_cfg 同一套实现。

    落盘格式是 Namespace(images='images_2', resolution=-1, ...)，
    必须剥掉 Namespace( ) 外壳、包成 dict(...) 再求值。直接 eval 内部
    那串 k=v 必然 SyntaxError —— verify_eval.py 早先就栽在这里，
    结果训练分辨率被静默丢弃，表格只显示"缺失"。
    """
    p = os.path.join(exp_dir, 'cfg_args')
    if not os.path.isfile(p):
        return None, '文件不存在'
    try:
        raw = open(p, encoding='utf-8', errors='replace').read().strip()
    except Exception as e:
        return None, '读取失败: %s' % e
    body = raw
    if body.startswith('Namespace(') and body.endswith(')'):
        body = body[len('Namespace('):-1]
    import ast
    try:
        node = ast.parse('dict(%s)' % body, mode='eval')
        return dict(eval(compile(ast.fix_missing_locations(node),
                                 '<cfg_args>', 'eval'),
                         {'__builtins__': {'dict': dict}}, {})), None
    except Exception as e:
        return None, '解析失败: %s' % e


def read_eval_cfg(exp_dir):
    p = os.path.join(exp_dir, 'eval_masked.json')
    if not os.path.isfile(p):
        return None
    try:
        return json.load(open(p, encoding='utf-8')).get('config', {})
    except Exception:
        return None


def model_exists(exp_dir, iteration):
    """确认 checkpoint 在，否则评测必然失败"""
    it = str(iteration)
    ply = os.path.join(exp_dir, 'point_cloud', 'iteration_' + it,
                       'point_cloud.ply')
    if os.path.isfile(ply):
        return True
    # iteration=-1 或目录命名不同时，退化为扫描
    base = os.path.join(exp_dir, 'point_cloud')
    if os.path.isdir(base):
        return any(os.path.isdir(os.path.join(base, d))
                   for d in os.listdir(base) if d.startswith('iteration_'))
    return False


def resolve_eval_res(exp_dir, variant, forced, iteration):
    """决定某组该用什么评测分辨率。

    优先级：--resolution 强制值 > cfg_args 里的训练分辨率 > 报错。
    绝不静默回落到 -1：那正是这次错配的来源。
    """
    if forced:
        return forced, '命令行强制指定'
    ca, err = read_cfg_args(exp_dir)
    if ca is None:
        return None, 'cfg_args %s，无法确定训练分辨率' % err
    tr = ca.get('resolution')
    if tr is None:
        return None, 'cfg_args 里没有 resolution 字段'
    # 官方约定 -1 表示"用 images 子目录的原分辨率，不再额外降采样"
    return int(tr), 'cfg_args resolution=%s' % tr


def run_eval(scene, variant, images, res, iteration, patch, n_patch,
             dry_run):
    cfg = SCENES[scene]
    exp = os.path.join('output', '%s_%s' % (variant, scene))
    cmd = [PY, os.path.join('src', 'eval_masked.py'),
           '-m', exp, '-s', cfg['src'], '--masks', cfg['masks'],
           '--iteration', str(iteration),
           '--patch', str(patch), '--n-patch', str(n_patch),
           '--out', os.path.join(exp, 'eval_masked.json')]
    if images:
        cmd += ['-i', images]
    if res and res > 1:
        cmd += ['-r', str(res)]
    elif res == -1:
        # -1 是官方的"不额外降采样"，eval_masked 内部会处理
        cmd += ['-r', '-1']
    print('  $ ' + ' '.join(cmd))
    if dry_run:
        print('    [dry-run] 未执行')
        return 0
    rc = subprocess.run(cmd, cwd=ROOT, env=_utf8_env()).returncode
    if rc != 0:
        print('    [失败] 退出码 %d' % rc)
    return rc


def fix_scene(scene, variants, iteration, patch, n_patch, forced_res,
              dry_run):
    print('=' * 74)
    print('场景 %s : %s' % (scene, ' vs '.join(variants)))
    print('=' * 74)

    if scene not in SCENES:
        print('  [跳过] 未知场景 %s（可用: %s）'
              % (scene, ', '.join(SCENES)))
        return False

    exps = {v: os.path.join('output', '%s_%s' % (v, scene)) for v in variants}

    # ---- 1. 旧评测的错配情况 ----
    print('\n--- 旧评测结果（修复前）---')
    print('  %-6s %-12s %-18s %s' % ('组', 'resolution', 'render_hw', '像素量'))
    old_hw = {}
    for v in variants:
        ec = read_eval_cfg(exps[v])
        if not ec:
            print('  %-6s %-12s' % (v, '(无 eval_masked.json)'))
            continue
        hw = ec.get('render_hw')
        old_hw[v] = tuple(hw) if hw else None
        px = (hw[0] * hw[1]) if hw else 0
        print('  %-6s %-12s %-18s %s'
              % (v, ec.get('resolution'), hw, '%.1f 万' % (px / 10000.0)
                 if px else '-'))
    hws = [h for h in old_hw.values() if h]
    if len(set(hws)) > 1:
        a, b = hws[0], hws[-1]
        print('  <<< 两组评测分辨率不同，像素量相差 %.1f 倍'
              % (max(a[0] * a[1], b[0] * b[1]) /
                 float(min(a[0] * a[1], b[0] * b[1]))))
        print('      这就是 delta 不可信的原因，下面重跑评测修复它。')
    elif hws:
        print('  两组评测分辨率一致（可能已修复过，或本来就没问题）')

    # ---- 2. 确定统一的评测分辨率 ----
    print('\n--- 训练分辨率（评测必须与之一致）---')
    res_of = {}
    for v in variants:
        r, why = resolve_eval_res(exps[v], v, forced_res, iteration)
        res_of[v] = r
        print('  [%s] resolution=%s   依据: %s' % (v, r, why))

    ok_res = [r for r in res_of.values() if r is not None]
    if len(ok_res) < len(variants):
        print()
        print('  [停手] 有组拿不到训练分辨率。')
        print('         不能猜、也不能回落到 -1，否则又是一次静默错配。')
        print('         两个办法:')
        print('           a) 确认两组训练用的同一分辨率后，加 '
              '--resolution N 强制指定；')
        print('           b) 补回 cfg_args（训练启动时本该落盘）。')
        return False

    if len(set(ok_res)) > 1:
        print()
        print('  [停手] 两组训练分辨率不同: %s'
              % {v: res_of[v] for v in variants})
        print('         这种情况重跑评测救不了 —— 模型是在不同分辨率下')
        print('         优化的，指标天然不可比。必须把其中一组按另一组的')
        print('         分辨率重训。')
        return False

    res = ok_res[0]
    images = SCENES[scene]['images']
    # cfg_args 里若记录了 images，以它为准（可能与 SCENES 默认不同）
    ca0, _ = read_cfg_args(exps[variants[0]])
    if ca0 and ca0.get('images'):
        images = ca0['images']
    print()
    print('  统一评测口径: images=%s  resolution=%s' % (images, res))

    # ---- 3. checkpoint 是否齐备 ----
    print('\n--- checkpoint 检查 ---')
    miss = []
    for v in variants:
        ok = model_exists(exps[v], iteration)
        print('  [%s] point_cloud: %s' % (v, 'OK' if ok else '缺失'))
        if not ok:
            miss.append(v)
    if miss:
        print()
        print('  [停手] %s 没有 checkpoint，评测无从渲染。' % ', '.join(miss))
        print('         需要先重训: python src\\run_experiments.py '
              '--scenes %s --variants %s --res-scale %s --data-device cpu'
              % (scene, ' '.join(miss), res if res > 1 else 1))
        return False

    # ---- 4. 重跑评测 ----
    print('\n--- 重跑评测（覆盖旧的错配结果）---')
    for v in variants:
        print('  [%s]' % v)
        rc = run_eval(scene, v, images, res, iteration, patch, n_patch,
                      dry_run)
        if rc != 0 and not dry_run:
            print('  [停手] %s 评测失败，后续分析无意义。' % v)
            return False
    if dry_run:
        print('\n  [dry-run] 以上命令均未执行。去掉 --dry-run 即实际重跑。')
        return True

    # ---- 5. 复核 ----
    print('\n--- 复核修复结果 ---')
    new_hw = {}
    for v in variants:
        ec = read_eval_cfg(exps[v]) or {}
        hw = ec.get('render_hw')
        new_hw[v] = tuple(hw) if hw else None
        print('  [%s] resolution=%s render_hw=%s'
              % (v, ec.get('resolution'), hw))
    vals = [h for h in new_hw.values() if h]
    if len(set(vals)) > 1:
        print('  [失败] 重跑后两组 render_hw 仍不一致，未修复。')
        return False
    print('  两组 render_hw 一致，评测口径已对齐。')
    return True


def main():
    ap = argparse.ArgumentParser(description='修复评测分辨率错配')
    ap.add_argument('--scenes', nargs='+', default=['kitchen'])
    ap.add_argument('--variants', nargs='+', default=['A0', 'A5'])
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--patch', type=int, default=64)
    ap.add_argument('--n-patch', type=int, default=64)
    ap.add_argument('--resolution', type=int, default=None,
                    help='强制指定评测分辨率，覆盖从 cfg_args 读到的值。'
                         '仅在确认两组训练同口径而 cfg_args 不可信时用')
    ap.add_argument('--dry-run', action='store_true',
                    help='只打印将执行的命令，不实际重跑')
    ap.add_argument('--no-analyze', action='store_true',
                    help='只重跑评测，不做配对分析')
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    os.chdir(ROOT)
    if len(args.variants) != 2:
        print('--variants 需要恰好两个组（配对对比），收到: %s'
              % args.variants)
        return 1

    fixed = []
    for sc in args.scenes:
        if fix_scene(sc, args.variants, args.iteration, args.patch,
                     args.n_patch, args.resolution, args.dry_run):
            fixed.append(sc)
        print()

    if not fixed:
        print('没有场景被修复，跳过配对分析。')
        return 1
    if args.dry_run or args.no_analyze:
        return 0

    # ---- 6. 重算配对分析 ----
    # 输出到带场景名的文件，避免覆盖 results/pair_stats.*
    # （那对文件此前被 analyze_pair 的默认输出路径误覆盖过一次）
    print('=' * 74)
    print('重算配对分析')
    print('=' * 74)
    tag = '_'.join(fixed)
    out_md = os.path.join('results', 'pair_stats_%s.md' % tag)
    cmd = [PY, os.path.join('src', 'analyze_pair.py'),
           '--scenes'] + fixed + \
          ['--variants'] + args.variants + ['--out', out_md]
    print('  $ ' + ' '.join(cmd))
    rc = subprocess.run(cmd, cwd=ROOT, env=_utf8_env()).returncode
    if rc != 0:
        print('  [失败] 配对分析退出码 %d' % rc)
        return rc
    print()
    print('  结果 -> %s' % out_md)
    print('  JSON -> %s' % out_md.replace('.md', '.json'))

    # ---- 7. 最后用 verify_eval 复核一遍 ----
    print()
    print('=' * 74)
    print('最终校验')
    print('=' * 74)
    cmd = [PY, os.path.join('src', 'verify_eval.py'),
           '--scenes'] + fixed + ['--variants'] + args.variants
    subprocess.run(cmd, cwd=ROOT, env=_utf8_env())
    return 0


if __name__ == '__main__':
    sys.exit(main())
