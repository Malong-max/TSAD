# -*- coding: utf-8 -*-
"""读 rank_geo_R0/R1.json 和两个训练日志，自动判定 P1/P2/P3。

判据全部来自 docs/rank_premise.md，跑前写死，本脚本只做算术，不含任何
可调阈值。阈值写成模块常量就是为了让"事后改判据"这件事在 git diff 里
藏不住。

用法：python src/rank_verdict.py
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

# ---- 判据阈值（docs/rank_premise.md，不许改）----
P1_MIN_RISE = 0.03      # 细长区断裂率上升的下限（绝对值）
P2_MAX_FRAC = 0.5       # 直边上升不得超过细长上升的这个比例
P3_MAX_DROP = 0.3       # 整图 PSNR 允许的最大下降 dB


def load_json(name):
    p = os.path.join(RES, name)
    if not os.path.isfile(p):
        sys.exit('缺文件：%s' % p)
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def pick(obj, iteration=30000):
    """geo_metrics 的 --out 可能是单个 dict 或按迭代的列表，两种都吃。"""
    if isinstance(obj, list):
        for r in obj:
            if r.get('iteration') == iteration:
                return r
        return obj[-1]
    if 'thin' in obj:
        return obj
    for v in obj.values():
        if isinstance(v, dict) and 'thin' in v:
            return v
    sys.exit('看不懂的 json 结构，手工检查 rank_geo_*.json')


def test_psnr(log_name, iteration=30000):
    """从训练日志抓 [ITER N] Evaluating test 的 PSNR。"""
    p = os.path.join(RES, log_name)
    if not os.path.isfile(p):
        return None
    pat = re.compile(r'\[ITER\s+(\d+)\]\s+Evaluating test:.*?PSNR\s+([0-9.]+)')
    got = {}
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = pat.search(line)
            if m:
                got[int(m.group(1))] = float(m.group(2))
    return got.get(iteration)


def main():
    r0 = pick(load_json('rank_geo_R0.json'))
    r1 = pick(load_json('rank_geo_R1.json'))

    t0, t1 = r0['thin']['break_rate'], r1['thin']['break_rate']
    e0, e1 = r0['edge']['break_rate'], r1['edge']['break_rate']
    d_thin, d_edge = t1 - t0, e1 - e0

    p0 = test_psnr('rank_R0.log')
    p1 = test_psnr('rank_R1.log')

    print('=' * 66)
    print('前提验证判定  (判据来自 docs/rank_premise.md，跑前写死)')
    print('resolution=%s  n_views=%s' % (r0.get('resolution'), r0.get('n_views')))
    print('=' * 66)

    ok1 = d_thin > P1_MIN_RISE
    print('P1 细长区断裂率上升 > %.2f' % P1_MIN_RISE)
    print('   R0 = %.4f   R1 = %.4f   差 = %+.4f   -> %s'
          % (t0, t1, d_thin, 'PASS' if ok1 else 'FAIL'))

    lim = d_thin * P2_MAX_FRAC
    ok2 = d_edge < lim
    print('P2 直边上升 < 细长上升的 %.0f%%（排除"整图都糊了"的平凡解释）'
          % (100 * P2_MAX_FRAC))
    print('   R0 = %.4f   R1 = %.4f   差 = %+.4f   上限 = %+.4f   -> %s'
          % (e0, e1, d_edge, lim, 'PASS' if ok2 else 'FAIL'))

    print('P3 整图 test PSNR 不低于 R0 - %.1f dB' % P3_MAX_DROP)
    if p0 is None or p1 is None:
        ok3 = False
        print('   取不到 PSNR（R0=%s R1=%s），检查日志里有没有 iter 30000 的'
              ' Evaluating test 行   -> FAIL' % (p0, p1))
    else:
        ok3 = (p1 - p0) >= -P3_MAX_DROP
        print('   R0 = %.3f   R1 = %.3f   差 = %+.3f dB   -> %s'
              % (p0, p1, p1 - p0, 'PASS' if ok3 else 'FAIL'))

    print('-' * 66)
    if ok1 and ok2 and ok3:
        print('三条全过 -> 前提成立，这个 trade-off 是真的，可以往方法上做。')
    else:
        bad = [n for n, o in (('P1', ok1), ('P2', ok2), ('P3', ok3)) if not o]
        print('未通过：%s -> 前提不成立。' % '、'.join(bad))
        print('按规矩：如实报告，不改判据、不改方向回纯分析。')
        if not ok1 and ok3:
            print('提示：P1 不过而 P3 过，通常说明 lambda 太小、正则没真正咬到'
                  '细长结构。先看 rank_erank.txt 确认形状是否被改变；'
                  '若形状没变才是调 lambda 重跑，并把每次 lambda 与结果'
                  '都记进 docs/rank_premise.md（条款 4）。')
    print('=' * 66)


if __name__ == '__main__':
    main()
