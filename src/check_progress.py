# -*- coding: utf-8 -*-
"""查看远程训练进度：当前迭代、速率、ETA、是否卡住、速率衰减趋势

## 为什么需要这个脚本

官方 train.py 用 tqdm 输出进度条，走 stderr；run_experiments.py 又把 stderr
合并进 train.log。结果是日志里塞满 `\\r` 回车符分隔的进度状态，PowerShell 直接
Get-Content -Tail 会读到乱码长行，看不清现在到底跑到第几步。

## 训练中途唯一可用的进度来源

本项目把 --save_iterations 和 --test_iterations 都只设在最后一次迭代，
且 thin_combined_log.json 也是训练结束时才写出。所以训练进行中：
  - point_cloud/ 目录是空的（没到保存点）
  - thin_combined_log.json 不存在
  - 只有 train.log 里的 tqdm 状态能反映进度
本脚本正是围绕这一点设计的。

## 速率衰减趋势是最有价值的诊断

A5 组关闭了占比断路器，细长高斯会无节制繁殖（bicycle 上最终 477 万）。
3DGS 渲染开销随高斯数量近似线性增长，所以一旦数量爆炸，it/s 会持续下滑，
表现为"越跑越慢、看起来像卡住"。本脚本会解析日志中所有进度状态，
输出 it/s 随迭代的衰减曲线，直接暴露这个现象。

## 用法

    python src\\check_progress.py A5_kitchen
    python src\\check_progress.py                 # 自动扫描 output 下所有 *_bicycle/*_kitchen 等
    python src\\check_progress.py A5_kitchen --quick   # 只读日志尾部，最快

参数可以是实验目录名（A5_kitchen），也可以直接给 train.log 的路径。
"""
import os
import re
import sys
import glob
import argparse
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# tqdm 进度状态：  45%|████▌     | 13500/30000 [12:34<15:20, 17.93it/s, Loss=...]
# 速率单位有两种：快于 1 it/s 时是 it/s，慢于时 tqdm 自动切成 s/it，必须都处理
PROG_RE = re.compile(
    r'(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\['
    r'(\d+(?::\d+){1,2})<'                       # 已用时间
    r'(\d+(?::\d+){1,2}|\?+)'                    # 剩余时间（未知时为 ?）
    r',\s*([\d.]+)\s*(it/s|s/it)'                # 速率与单位
)
LOSS_RE = re.compile(r'Loss=([\d.eE+-]+)')


def parse_hms(s):
    """把 'MM:SS' 或 'H:MM:SS' 转成秒"""
    try:
        parts = [int(x) for x in s.split(':')]
    except (ValueError, AttributeError):
        return None
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return None


def fmt_dur(sec):
    """秒 -> '3小时12分' 这样的可读串"""
    if sec is None:
        return '?'
    sec = int(sec)
    if sec < 60:
        return '%d秒' % sec
    if sec < 3600:
        return '%d分%d秒' % (sec // 60, sec % 60)
    return '%d小时%d分' % (sec // 3600, (sec % 3600) // 60)


def read_states(log_path, quick=False):
    """解析日志中所有 tqdm 进度状态，按迭代去重（保留每个迭代的最后状态）

    quick=True 时只读文件尾部 8MB，用于秒级响应；否则读全文以获取衰减趋势。
    """
    size = os.path.getsize(log_path)
    tail_bytes = 8 * 1024 * 1024
    with open(log_path, 'rb') as f:
        if quick and size > tail_bytes:
            f.seek(size - tail_bytes)
            f.readline()          # 丢掉可能被截断的半行
        raw = f.read()
    text = raw.decode('utf-8', errors='replace')

    states = {}
    # 先按 \r 和 \n 切块；含 '%|' 才可能是进度状态，这个预筛能省掉大量正则开销
    for chunk in re.split(r'[\r\n]', text):
        if '%|' not in chunk:
            continue
        m = PROG_RE.search(chunk)
        if not m:
            continue
        pct, cur, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
        used = parse_hms(m.group(4))
        remain = None if '?' in m.group(5) else parse_hms(m.group(5))
        val = float(m.group(6))
        unit = m.group(7)
        rate = val if unit == 'it/s' else (1.0 / val if val > 0 else None)
        lm = LOSS_RE.search(chunk)
        states[cur] = dict(pct=pct, cur=cur, total=total, used=used,
                           remain=remain, rate=rate, unit=unit,
                           loss=float(lm.group(1)) if lm else None)
    return [states[k] for k in sorted(states)]


def find_log(target):
    """把用户给的参数解析成 train.log 路径"""
    if os.path.isfile(target):
        return target
    cand = os.path.join(ROOT, 'output', target, 'train.log')
    if os.path.isfile(cand):
        return cand
    hits = glob.glob(os.path.join(ROOT, 'output', '*', target, 'train.log'))
    if hits:
        return hits[0]
    hits = glob.glob(os.path.join(ROOT, target, 'train.log'))
    if hits:
        return hits[0]
    return None


def report(target, quick=False):
    log = find_log(target)
    if not log:
        print('[%s] 找不到 train.log（目录不存在，或训练还没启动）' % target)
        return False

    exp = os.path.dirname(log)
    st = os.stat(log)
    age = (datetime.now().timestamp() - st.st_mtime)

    print('=' * 74)
    print('实验目录 : %s' % exp)
    print('日志文件 : %s  (%.1f MB)' % (log, st.st_size / 1048576.0))
    print('日志更新 : %s' % datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S'))
    print('距今     : %s' % fmt_dur(age))
    print('=' * 74)

    states = read_states(log, quick=quick)
    if not states:
        print('  日志里没有解析到 tqdm 进度状态。')
        print('  可能原因：训练刚启动还在加载数据 / 进程已异常退出 / 日志被 --quiet 吞掉')
        print('\n  日志末尾 800 字符：')
        with open(log, encoding='utf-8', errors='replace') as f:
            f.seek(max(0, st.st_size - 800))
            print('  ' + f.read().replace('\n', '\n  '))
        return False

    last = states[-1]
    print('  当前进度 : %d / %d  (%d%%)' % (last['cur'], last['total'], last['pct']))
    print('  已用时间 : %s' % fmt_dur(last['used']))
    print('  当前速率 : %.2f %s' % (last['rate'] if last['rate'] else 0, last['unit']))
    if last['loss'] is not None:
        print('  当前Loss : %.6f' % last['loss'])

    # ETA：优先用 tqdm 自己算的剩余时间，否则用当前速率外推
    if last['remain'] is not None:
        print('  预计剩余 : %s' % fmt_dur(last['remain']))
    elif last['rate']:
        left = (last['total'] - last['cur']) / last['rate']
        print('  预计剩余 : %s（按当前速率外推）' % fmt_dur(left))
    if last['rate']:
        total_est = last['total'] / last['rate']
        print('  按当前速率跑完全程约需 : %s' % fmt_dur(total_est))

    # --- 训练状态判定 ---
    # 完成与否必须以【当前这一轮的 train.log】为准，绝不能拿旧产物当证据。
    # 关键坑：run_experiments.py --force 重训时用 open(log,'w') 重写
    # train.log，但【不删除】上一轮遗留的 thin_combined_log.json /
    # point_cloud.ply / eval_masked.json。早先这里把致密化日志当"已完成"
    # 的首要证据，结果正在重跑的 A3/A5 会被误报成跑完（本项目实测踩过）。
    # 判定顺序改为：
    #   1. 当前 log 的 tqdm 到达 total / 打印 Training complete -> 本轮真结束
    #   2. 否则 log 仍在更新且进度未满 -> 本轮正在运行（--force 重跑最常见）
    #   3. 旧产物只在本轮确已结束时作佐证，并用 mtime 检测是否陈旧
    print()
    with open(log, encoding='utf-8', errors='replace') as f:
        f.seek(max(0, st.st_size - 4096))
        tail_text = f.read()
    reached_end = last['cur'] >= last['total']
    said_complete = 'Training complete' in tail_text

    # 完成产物是否"新鲜"：train.log 每轮以 'w' 重写，其 mtime 反映本轮最后
    # 写入时刻；致密化日志在训练结束时写，正常应不早于 log。若它明显早于
    # log，说明属于上一轮，不能作为本轮已完成的证据。留 60s 写盘/时钟误差。
    tl_path = os.path.join(exp, 'thin_combined_log.json')
    tl_exists = os.path.isfile(tl_path)
    tl_fresh = False
    if tl_exists:
        try:
            tl_fresh = os.path.getmtime(tl_path) >= st.st_mtime - 60
        except OSError:
            tl_fresh = False

    if reached_end or said_complete:
        # 本轮 tqdm 已走完 / 已打印收尾 —— 这才是本轮真正结束的证据
        print('  [已完成] 本轮训练已结束（进度 %d/%d，complete 标记=%s）。'
              % (last['cur'], last['total'], '有' if said_complete else '无'))
        print('           日志停止更新是正常现象，不是卡住。')
        if tl_exists and tl_fresh:
            print('           致密化日志已生成，收尾正常。')
        elif tl_exists and not tl_fresh:
            print('           [注意] 致密化日志早于本轮 train.log，疑为上一轮'
                  '遗留，本轮是否正常写出待确认。')
        if os.path.isfile(os.path.join(exp, 'eval_masked.json')):
            print('           评测结果已生成，本实验可直接用于对比分析。')
        else:
            print('           评测尚未执行，可运行 eval_masked.py 补齐。')
    elif tl_exists and not tl_fresh:
        # 有旧产物、但本轮 log 还没走到头 -> 正在重跑，旧产物是上一轮的
        print('  [运行中] 本轮训练进行中（进度 %d/%d，%d%%，日志 %s 前更新）。'
              % (last['cur'], last['total'], last['pct'], fmt_dur(age)))
        print('           目录里的致密化日志/点云/评测是上一轮 --force 前的'
              '遗留，重训不会先删，勿当作已完成。')
    elif age > 1800:
        print('  [警告] 日志已 %s 没有更新，但进度只有 %d%%。' % (fmt_dur(age), last['pct']))
        print('         说明单步耗时已超过约 %s，' % fmt_dur(age))
        print('         这通常是高斯数量爆炸导致渲染极慢，或进程已僵死。')
        print('         建议执行 nvidia-smi 看 GPU 利用率：')
        print('           利用率高 -> 还在算，只是很慢；')
        print('           利用率接近 0 -> 进程僵死，可以终止。')
    elif age > 300:
        print('  [注意] 日志已 %s 未更新，可能单步很慢，也可能即将结束。' % fmt_dur(age))
    else:
        print('  [运行中] 日志 %s 前有更新，训练仍在推进。' % fmt_dur(age))

    # --- 速率趋势：区分"正常致密化曲线"与"高斯数量真爆炸" ---
    #
    # 判据不能用"末端速率 / 初期速率"。3DGS 的正常曲线本来就是
    # 初期高（高斯少）-> 致密化期间持续下降（高斯增多）-> densify_until_iter
    # 之后回升或走平（数量不再增长）。bicycle 实测就是
    # 38 -> 15 -> 9 -> 7.28(最低) -> 7.6 -> 8.82，末端回升，属正常。
    # 用末端/初期=0.23 会把这条正常曲线误判成爆炸。
    #
    # 真正的爆炸信号是**尾部仍在下降**：致密化早已结束，速率却还在掉，
    # 说明高斯数量仍在失控增长（例如无断路器时细长高斯无限繁殖）。
    if not quick and len(states) >= 6:
        print()
        print('  速率趋势（it/s 随迭代变化）:')
        print('  %-10s %-12s %-12s %s' % ('iter', 'it/s', '已用', '相对首段'))
        n = len(states)
        picks = sorted(set([0, n // 8, n // 4, n // 2, 3 * n // 4, 7 * n // 8, n - 1]))
        base = None
        for i in picks:
            s = states[i]
            if not s['rate']:
                continue
            if base is None:
                base = s['rate']
            print('  %-10d %-12.2f %-12s %.2fx'
                  % (s['cur'], s['rate'], fmt_dur(s['used']), s['rate'] / base))

        rates = [(s['cur'], s['rate']) for s in states if s['rate']]
        if len(rates) >= 6:
            # 最低速率出现在哪一步
            min_it, min_rate = min(rates, key=lambda x: x[1])
            # 尾部（最后 1/4 进度）的平均速率 vs 最低速率
            tail = [r for it, r in rates if it >= min_it]
            tail_mean = sum(tail) / len(tail)
            last_rate = rates[-1][1]
            first = rates[0][1]

            print()
            print('  最低速率 %.2f it/s @ iter %d，末端 %.2f it/s，'
                  '初期 %.2f it/s' % (min_rate, min_it, last_rate, first))

            # 尾部相对最低点是否回升
            recovery = last_rate / min_rate if min_rate else 1.0
            # 尾部后半段 vs 尾部前半段，判断致密化结束后是否仍在恶化
            tail_half = rates[len(rates) * 3 // 4:]
            if len(tail_half) >= 4:
                q1 = tail_half[:len(tail_half) // 2]
                q2 = tail_half[len(tail_half) // 2:]
                m1 = sum(r for _, r in q1) / len(q1)
                m2 = sum(r for _, r in q2) / len(q2)
                tail_slope = m2 / m1 if m1 else 1.0
            else:
                tail_slope = 1.0
                m1 = m2 = last_rate

            print('  末端/最低点 = %.2fx   尾段后半/前半 = %.2fx'
                  % (recovery, tail_slope))

            if tail_slope < 0.8 and recovery < 0.9:
                print()
                print('  [诊断] 致密化结束后速率仍在持续下滑（尾段后半比前半慢 '
                      '%.0f%%）。' % ((1 - tail_slope) * 100))
                print('         这不是正常的致密化曲线，而是高斯数量仍在失控增长。')
                print('         若本实验是无断路器配置（如 A5），属预期行为；')
                print('         但训练时间会远超预估，可考虑终止并改用带断路器的配置。')
            elif recovery >= 1.0:
                print()
                print('  [诊断] 速率在致密化结束后回升（末端比最低点快 %.0f%%），'
                      % ((recovery - 1) * 100))
                print('         这是正常的 3DGS 速率曲线：初期高斯少 -> 致密化期间')
                print('         增多变慢 -> 致密化结束后数量稳定、速率回升。无爆炸迹象。')
            else:
                print()
                print('  [诊断] 速率在致密化结束后走平（末端为最低点的 %.2fx），' % recovery)
                print('         曲线形态正常，无明显爆炸。')

    # --- 产物状态 ---
    print()
    pcs = sorted(glob.glob(os.path.join(exp, 'point_cloud', 'iteration_*')))
    if pcs:
        print('  已保存的点云 : %s' % ', '.join(os.path.basename(p) for p in pcs))
    else:
        print('  已保存的点云 : 无（本项目只在最后一次迭代保存，属正常）')
    tl = os.path.join(exp, 'thin_combined_log.json')
    print('  致密化日志   : %s' % ('已生成（说明训练已结束）' if os.path.isfile(tl)
                                      else '尚未生成（训练结束时才写出）'))
    ev = os.path.join(exp, 'eval_masked.json')
    print('  评测结果     : %s' % ('已生成' if os.path.isfile(ev) else '尚未生成'))
    return True


def main():
    ap = argparse.ArgumentParser(description='查看 3DGS 训练进度')
    ap.add_argument('targets', nargs='*',
                    help='实验目录名（如 A5_kitchen）或 train.log 路径；'
                         '不给则自动扫描 output 下所有实验')
    ap.add_argument('--quick', action='store_true',
                    help='只读日志尾部 8MB，响应更快，但不输出速率衰减趋势')
    args = ap.parse_args()

    targets = args.targets
    if not targets:
        cands = sorted(glob.glob(os.path.join(ROOT, 'output', '*', 'train.log')))
        if not cands:
            print('output 下没有找到任何 train.log')
            return 1
        targets = [os.path.basename(os.path.dirname(c)) for c in cands]
        print('未指定目标，自动扫描到 %d 个实验：%s\n'
              % (len(targets), ', '.join(targets)))

    ok = 0
    for t in targets:
        if report(t, quick=args.quick):
            ok += 1
        print()
    print('共 %d/%d 个实验成功读取进度' % (ok, len(targets)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
