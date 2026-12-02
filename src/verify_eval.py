# -*- coding: utf-8 -*-
"""评测前提校验：确认两组结果是否真的可比

analyze_pair.py 只按视角名对齐两组 per_view 数据，**不校验两组的评测
配置是否一致**。这意味着如果 A0 在全分辨率评测、A5 在 r=2 评测，
脚本会照常算出一堆"显著"的 delta，而数字全是分辨率差异造成的假象。

本项目已经因此栽过一次：人工漏传 -r 2，评测跑在全分辨率，PSNR 假性
下降 6 dB。这次 kitchen 出现 +1.17 dB 的异常大增益，必须先排除同类
反向错配（A0 评测分辨率高于 A5 -> A0 显得更差 -> 虚增 A5 的增益）。

用法（在项目根目录）:
    python src\\verify_eval.py --scenes kitchen
    python src\\verify_eval.py --scenes bicycle --variants A0 A5
    python src\\verify_eval.py --scenes kitchen --variants A0 A5 --strict

--strict: 任一校验不通过即以非零码退出，可用于批量脚本的前置闸门。
"""
import os
import sys
import json
import ast
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read_cfg_args(exp_dir):
    """读训练时落盘的 cfg_args，返回 dict。

    落盘格式是 `Namespace(images='images_2', resolution=-1, ...)`，
    直接 ast.literal_eval 或 eval 那一串 `k=v, k=v` 都会失败。
    必须剥掉 Namespace( ) 外壳、再包成 dict(...) 求值 —— 与
    eval_masked.read_train_cfg 采用同一套已被验证的实现。
    此前这里直接 eval 内部串，必然 SyntaxError，于是训练分辨率
    被静默丢弃、表格里只显示"缺失"，把最关键的线索藏了起来。
    """
    p = os.path.join(exp_dir, 'cfg_args')
    if not os.path.isfile(p):
        return {'__missing_file__': True}
    try:
        raw = open(p, encoding='utf-8', errors='replace').read().strip()
    except Exception as e:
        return {'__read_error__': '%s: %s' % (type(e).__name__, e)}
    body = raw
    if body.startswith('Namespace(') and body.endswith(')'):
        body = body[len('Namespace('):-1]
    try:
        node = ast.parse('dict(%s)' % body, mode='eval')
        # globals 必须提供 dict，否则空 __builtins__ 会 NameError
        return dict(eval(compile(ast.fix_missing_locations(node),
                                 '<cfg_args>', 'eval'),
                         {'__builtins__': {'dict': dict}}, {}))
    except Exception as e:
        return {'__parse_error__': '%s: %s' % (type(e).__name__, e),
                '__raw__': raw[:200]}


def read_eval(exp_dir):
    p = os.path.join(exp_dir, 'eval_masked.json')
    if not os.path.isfile(p):
        return None, None
    try:
        d = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        return None, '%s: %s' % (type(e).__name__, e)
    return d, None


def read_thin_log(exp_dir):
    """读致密化日志，取最终高斯数与细长占比。

    thin_combined.py 实际落盘的是 dict：
        {installed, cfg{...}, final_iteration, n_split_events,
         ad_log[...], split_log[{iter,n_split,n_thin_split,n_total,
                                 thin_frac_all,n_gated,gated_frac,
                                 breaker_active,...}]}
    早期版本这里按 list 处理，结果正常日志被误判成"日志为空"，
    把"方法是否生效、高斯数多少"这两个最关键的信息全掩盖了。
    两种结构都支持。
    """
    p = os.path.join(exp_dir, 'thin_combined_log.json')
    if not os.path.isfile(p):
        return None
    try:
        rec = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        return {'parse_error': '%s: %s' % (type(e).__name__, e)}

    if isinstance(rec, dict):
        out = {}
        if 'installed' in rec:
            out['installed'] = rec['installed']
        if 'final_iteration' in rec:
            out['final_iter'] = rec['final_iteration']
        if 'n_split_events' in rec:
            out['n_split_events'] = rec['n_split_events']
        cfg = rec.get('cfg')
        if isinstance(cfg, dict):
            # 这几个开关直接决定跑的是哪个消融组，必须显示出来
            for k in ('ours_thin', 'thin_frac_cap', 'thin_grad_scale',
                      'directional', 'keep_short', 'ad_gamma',
                      'ad_two_sided'):
                if k in cfg:
                    out[k] = cfg[k]
        for key in ('split_log', 'ad_log'):
            rows = rec.get(key)
            if isinstance(rows, list) and rows and isinstance(rows[-1], dict):
                last = rows[-1]
                out['%s_n' % key] = len(rows)
                for k in ('iter', 'n_total', 'n_split', 'n_thin_split',
                          'thin_frac_all', 'n_gated', 'gated_frac',
                          'breaker_active'):
                    if k in last:
                        v = last[k]
                        out[k] = round(v, 4) if isinstance(v, float) else v
        if len(out) == 0:
            return {'note': '日志存在但无可识别字段'}
        return out

    # 兼容 list 结构
    if isinstance(rec, list) and rec and isinstance(rec[-1], dict):
        last = rec[-1]
        out = {'rows': len(rec)}
        for k in ('iter', 'n_gauss', 'n_thin', 'thin_frac_all', 'gated_frac',
                  'breaker_active'):
            if k in last:
                out[k] = last[k]
        return out
    return {'note': '日志为空'}


# 必须完全一致才可比；不一致就说明 delta 里混进了配置差异
CRITICAL = ['resolution', 'images', 'render_hw', 'iteration', 'masks',
            'source', 'patch', 'n_patch']


def check_scene(scene, variants, strict):
    print('=' * 74)
    print('场景 : %s     对比 : %s' % (scene, ' vs '.join(variants)))
    print('=' * 74)

    exps = [('output/%s_%s' % (v, scene)) for v in variants]
    data = {}
    for v, e in zip(variants, exps):
        d, err = read_eval(e)
        data[v] = {'dir': e, 'eval': d, 'err': err,
                   'cfgargs': read_cfg_args(e),
                   'thin': read_thin_log(e)}
        if d is None:
            print('  [%s] eval_masked.json 缺失或不可读%s'
                  % (v, '（%s）' % err if err else ''))

    usable = [v for v in variants if data[v]['eval']]
    if len(usable) < 2:
        print('\n  [无法校验] 可比组不足 2 个，先把评测跑出来。')
        return False

    # ---- 1. 评测配置逐项对照 ----
    print('\n--- 评测配置（eval_masked.json -> config）---')
    cfgs = {v: data[v]['eval'].get('config', {}) for v in usable}
    keys = []
    for v in usable:
        for k in cfgs[v]:
            if k not in keys:
                keys.append(k)
    keys = [k for k in CRITICAL if k in keys] + \
           [k for k in keys if k not in CRITICAL]

    # model 字段本就该不同（两组指向各自的输出目录），报"不一致"是假警报，
    # 会淹没真正要紧的分辨率不一致。这类字段单独列出不参与判定。
    EXPECT_DIFFER = ('model',)
    print('  %-14s %s' % ('字段', '  |  '.join('%-24s' % v for v in usable)))
    bad_keys = []
    for k in keys:
        vals = []
        for v in usable:
            x = cfgs[v].get(k)
            vals.append('缺失' if x is None else str(x))
        uniq = set(vals)
        flag = ''
        if len(uniq) > 1 and k not in EXPECT_DIFFER:
            flag = '   <<< 不一致!'
            if k in CRITICAL:
                bad_keys.append(k)
        print('  %-14s %s%s' % (k, '  |  '.join('%-24s' % x for x in vals),
                                flag))

    # ---- 2. 训练配置（cfg_args）对照 ----
    #
    # 关键：cfg_args 缺失时，eval_masked.py 读不到训练分辨率，会回落成
    # resolution=-1（见其 read_train_cfg + 第 476-481 行）。所以评测配置里
    # 出现的 -1 只代表"没读到"，不代表训练真的是全分辨率。两组若一组有
    # cfg_args 一组没有，评测分辨率就会一个是 -1 一个是 2，delta 全是假象。
    print('\n--- 训练配置（cfg_args，训练启动时落盘）---')
    tkeys = ['images', 'resolution', 'data_device', 'eval']
    ca_state = {}
    for v in usable:
        ca = data[v]['cfgargs'] or {}
        if ca.get('__missing_file__'):
            ca_state[v] = '文件不存在'
        elif ca.get('__read_error__'):
            ca_state[v] = '读取失败: %s' % ca['__read_error__']
        elif ca.get('__parse_error__'):
            ca_state[v] = '解析失败: %s' % ca['__parse_error__']
        elif not ca:
            ca_state[v] = '解析为空'
        else:
            ca_state[v] = 'OK'
        print('  [%s] cfg_args: %s' % (v, ca_state[v]))
        if ca.get('__parse_error__') or ca.get('__read_error__'):
            print('        原始内容: %s' % ca.get('__raw__', '(无)'))

    n_ok = sum(1 for v in usable if ca_state[v] == 'OK')
    if n_ok == 0:
        print()
        print('  <<< 两组都没有可用的 cfg_args。这意味着 eval_masked.py 无法')
        print('      自动继承训练分辨率，评测时用的是命令行传的 -r（或默认 -1）。')
        print('      此时两组评测分辨率是否一致，完全取决于人工传参是否一致，')
        print('      这正是本项目此前踩过的坑：一组 -1 一组 2，指标不可比。')
        bad_keys.append('两组均缺 cfg_args，评测分辨率无训练口径可依')
    elif n_ok < len(usable):
        bad_keys.append('部分组缺 cfg_args，评测分辨率口径不统一')
    else:
        print('  %-14s %s' % ('字段', '  |  '.join('%-24s' % v for v in usable)))
        for k in tkeys:
            vals = []
            for v in usable:
                ca = data[v]['cfgargs'] or {}
                x = ca.get(k)
                vals.append('缺失' if x is None else str(x))
            flag = '   <<< 不一致!' if len(set(vals)) > 1 else ''
            if k == 'resolution' and len(set(vals)) > 1:
                bad_keys.append('cfg_args.resolution 不一致（训练分辨率不同，'
                                '需重训而非仅重评测）')
            print('  %-14s %s%s' % (k, '  |  '.join('%-24s' % x for x in vals),
                                    flag))

    # ---- 3. 评测分辨率 vs 训练分辨率 是否一致 ----
    print('\n--- 评测是否用了与训练相同的分辨率 ---')
    for v in usable:
        ca = data[v]['cfgargs'] or {}
        ec = cfgs[v]
        tr = ca.get('resolution')
        ev = ec.get('resolution')
        hw = ec.get('render_hw')
        if tr is None or ev is None:
            print('  [%s] 信息不全（训练 r=%s, 评测 r=%s）' % (v, tr, ev))
            continue
        ok = (str(tr) == str(ev))
        print('  [%s] 训练 r=%s  评测 r=%s  render_hw=%s  -> %s'
              % (v, tr, ev, hw, '一致' if ok else '<<< 错配!'))
        if not ok:
            bad_keys.append('%s 训练/评测分辨率错配' % v)

    # ---- 4. 视角集合是否相同 ----
    print('\n--- 视角配对 ---')
    names = {}
    for v in usable:
        names[v] = [r.get('name') for r in data[v]['eval'].get('per_view', [])]
    for v in usable:
        print('  [%s] %d 个视角' % (v, len(names[v])))
    if len(usable) == 2:
        a, b = usable
        sa, sb = set(names[a]), set(names[b])
        if sa != sb:
            print('  <<< 视角集合不同! 仅 %s 有: %s'
                  % (a, sorted(sa - sb)[:5]))
            print('                仅 %s 有: %s' % (b, sorted(sb - sa)[:5]))
            bad_keys.append('视角集合不同')
        else:
            print('  视角名完全一致，可按名配对')

    # ---- 5. 高斯数与方法是否生效 ----
    print('\n--- 方法生效情况 ---')
    for v in usable:
        t = data[v]['thin']
        if t is None:
            print('  [%s] 无 thin_combined_log.json（基线组应如此；'
                  'ours 组则是方法未生效）' % v)
        else:
            print('  [%s] %s' % (v, t))

    # ---- 结论 ----
    print('\n' + '-' * 74)
    if bad_keys:
        print('  [不通过] 发现 %d 处影响可比性的问题:' % len(bad_keys))
        for k in bad_keys:
            print('     - %s' % k)
        print()
        print('  在这种情况下 analyze_pair.py 算出的 delta 与显著性都不可信，')
        print('  差异可能主要来自配置不同，而非方法本身。')
        print('  请让两组用完全相同的评测配置重跑 eval_masked.py。')
        return False
    print('  [通过] 两组评测配置完全一致，per_view 可比，delta 可信。')
    return True


def main():
    ap = argparse.ArgumentParser(description='评测前提校验')
    ap.add_argument('--scenes', nargs='*', default=['kitchen'])
    ap.add_argument('--variants', nargs='*', default=['A0', 'A5'])
    ap.add_argument('--strict', action='store_true',
                    help='任一场景不通过即以退出码 1 结束')
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    os.chdir(ROOT)
    ok_all = True
    for sc in args.scenes:
        if not check_scene(sc, args.variants, args.strict):
            ok_all = False
        print()
    if args.strict and not ok_all:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
