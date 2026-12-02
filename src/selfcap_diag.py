# -*- coding: utf-8 -*-
"""自建数据集流水线的**事后体检**：一次跑完，把断点和关键数一起打出来。

为什么要单独一个脚本：上一轮在 12GB 机器上跑 && 长链，结果只拿回一个
sc_plantF_R0.log，geo json 没有。&& 遇到非零退出就停，而 `>` 重定向是在
进程启动前就把文件建好的 —— 所以"log 存在"根本不说明训练成功，真正的
回溯信息在 log 尾部，而 COLMAP 注册率和 thin_probe 的 Q1 判定是直接打屏的，
窗口一关就没了。那两个数恰恰是后面一切指标的前提。

这个脚本不重跑任何耗时步骤，只读磁盘状态，几秒出结果：
  A 抽帧    input/ 帧数、分辨率（确认黑边裁掉了）
  B 位姿    sparse/0 是否存在、注册率 = 注册帧 / 输入帧
  C 存盘点  point_cloud/iteration_* 有哪些，geo_metrics 要的都在不在
  D 训练    log 尾部、是否跑到目标迭代、有没有 Traceback
  E 指标    geo json 在不在；在就把 break_rate 和逐视角为 0 的比例算出来
"""
import os
import sys
import json
import argparse

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

# geo_metrics.py --iters 要的存盘点。缺哪个它就静默跳过，
# 所以这里显式列出来核对，不靠人记。
WANT_ITERS = (7000, 30000)


class Tee(object):
    """同时写屏幕和文件。

    不靠命令行 `>` 重定向：远程桌面上长输出拷不动，而且重定向容易漏写
    （上一轮 COLMAP 注册率和 thin_probe 的 Q1 判定就是这么丢的）。
    脚本自己保证落盘，用户只要传文件回来。
    """

    def __init__(self, path):
        self.f = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()

    def close(self):
        self.f.close()


def hr(title):
    print('\n' + '=' * 68)
    print(title)
    print('=' * 68)


def check_frames(scene):
    """A 抽帧：帧数 + 分辨率。返回输入帧数，供注册率用。"""
    hr('A 抽帧')
    n = 0
    for sub in ('input', 'images'):
        d = os.path.join(scene, sub)
        if not os.path.isdir(d):
            print('%-8s 不存在' % sub)
            continue
        fs = [f for f in sorted(os.listdir(d))
              if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        wh = ''
        if fs:
            try:
                import cv2
                im = cv2.imread(os.path.join(d, fs[0]))
                if im is not None:
                    wh = '  首帧 %dx%d' % (im.shape[1], im.shape[0])
                    # 竖拍填充源裁完应是 608x1080；还是 1920x1080
                    # 说明黑边没裁掉，COLMAP 主点会偏
                    if im.shape[1] == 1920:
                        wh += '  <- 宽还是 1920，黑边没裁！'
            except Exception as e:
                wh = '  (读图失败 %s)' % e
        print('%-8s %d 帧%s' % (sub, len(fs), wh))
        if sub == 'input':
            n = len(fs)
    if n and n < 80:
        print('帧数偏少（<80）。COLMAP 匹配和测试集都会吃紧，考虑提高 --fps。')
    return n


def check_pose(scene, n_input):
    """B 位姿：注册率。位姿不可信时后面所有指标都建在沙子上。"""
    hr('B 位姿（COLMAP）')
    sp = os.path.join(scene, 'sparse', '0')
    if not os.path.isdir(sp):
        root = os.path.join(scene, 'sparse')
        print('sparse/0 不存在。', 'sparse/ 下有:',
              os.listdir(root) if os.path.isdir(root) else '（连 sparse/ 都没有）')
        print('-> COLMAP 这步就没成。先重跑 run_colmap.py，别往下看了。')
        return
    print('sparse/0 文件:', sorted(os.listdir(sp)))
    sys.path.insert(0, _HERE)
    try:
        from colmap_io import load_colmap_frames
        fr = load_colmap_frames(scene)
    except Exception as e:
        print('读取位姿失败: %s: %s' % (type(e).__name__, e))
        return
    print('注册帧 %d / 输入 %d' % (len(fr), n_input), end='')
    if n_input:
        rate = len(fr) / float(n_input)
        print('  注册率 %.1f%%' % (rate * 100))
        if rate < 0.8:
            print('注册率 <80%，位姿质量可疑。处置顺序：'
                  '--camera SIMPLE_RADIAL -> 提高 --fps -> 换场景。')
    else:
        print()
    # 3DGS 的 LLFF HOLD 是每 8 帧取 1 做测试
    print('--eval 下测试视角约 %d 个' % (len(fr) // 8))


def check_ckpt(model):
    """C 存盘点：geo_metrics 要的迭代在不在。"""
    hr('C 存盘点')
    pc = os.path.join(model, 'point_cloud')
    if not os.path.isdir(pc):
        print('%s 下没有 point_cloud/ -> 训练没活到第一次存盘。' % model)
        return []
    have = []
    for d in sorted(os.listdir(pc)):
        if d.startswith('iteration_'):
            ply = os.path.join(pc, d, 'point_cloud.ply')
            mb = os.path.getsize(ply) / 1e6 if os.path.isfile(ply) else -1
            print('%-18s %s' % (d, '%.1f MB' % mb if mb >= 0 else '缺 ply！'))
            if mb > 0:
                have.append(int(d.split('_')[1]))
    miss = [i for i in WANT_ITERS if i not in have]
    if miss:
        print('缺 %s。geo_metrics.py 对缺的迭代是静默跳过的，'
              '两个点都要才有 7000->30000 的对比。' % miss)
        print('训练时 --save_iterations 必须写成 7000 30000。')
    return have


def check_log(log, tail_n):
    """D 训练 log：跑到哪了、有没有崩。"""
    hr('D 训练 log')
    if not os.path.isfile(log):
        print('%s 不存在' % log)
        return
    sz = os.path.getsize(log)
    print('%s  %.1f KB' % (log, sz / 1024.0))
    if sz == 0:
        print('log 是空的 —— `>` 重定向在进程启动前就建好文件了，'
              '空文件说明 python 根本没启动（命令行或解释器路径的问题）。')
        return
    with open(log, encoding='utf-8', errors='replace') as f:
        lines = f.read().splitlines()
    err = [i for i, l in enumerate(lines)
           if 'Traceback' in l or 'Error' in l or 'error' in l]
    psnr = [l for l in lines if 'Evaluating test' in l]
    for l in psnr:
        print('  ' + l.strip())
    if err:
        print('\n发现 %d 处报错关键字，首处在第 %d 行：' % (len(err), err[0] + 1))
        for l in lines[err[0]:err[0] + tail_n]:
            print('  ' + l.rstrip())
    else:
        print('\nlog 尾部 %d 行：' % tail_n)
        for l in lines[-tail_n:]:
            print('  ' + l.rstrip())


def check_geo(path):
    """E 指标：break_rate 的量程 —— 定 P1 阈值就靠这个。

    truck 的教训：R0 基线断裂率 0.007，32 个视角里 24 个恰好为 0，
    而 P1 要求上升 0.03。指标满量程和要求的变化量同一个数量级，
    这种判据无论方法对错都会 FAIL。所以这里必须同时看
    均值和"逐视角为 0 的比例"，后者才是量程见底的信号。
    """
    hr('E 几何指标（定 P1 阈值的依据）')
    if not os.path.isfile(path):
        print('%s 不存在 -> geo_metrics.py 没跑成或没跑到。' % path)
        return
    with open(path, encoding='utf-8') as f:
        recs = json.load(f)
    if isinstance(recs, dict):
        recs = [recs]
    for r in recs:
        t, e = r['thin'], r['edge']
        pv = r.get('per_view', [])
        zt = [v for v in pv
              if v['thin']['n'] and not (v['thin']['break_rate'] > 0)]
        nt = [v for v in pv if not v['thin']['n']]
        print('\niter %d  视角 %d' % (r['iteration'], r['n_views']))
        print('  细长 n=%-5d 召回=%.4f 完整=%.4f 断裂率=%.4f'
              % (t['n'], t['recall'], t['coverage'], t['break_rate']))
        print('  直边 n=%-5d 召回=%.4f 完整=%.4f 断裂率=%.4f'
              % (e['n'], e['recall'], e['coverage'], e['break_rate']))
        print('  细长断裂率为 0 的视角 %d/%d；无细长线段的视角 %d/%d'
              % (len(zt), len(pv), len(nt), len(pv)))
        print('  平均细长线段 %.1f 条/视角'
              % (t['n'] / float(max(r['n_views'], 1))))
        if t['break_rate'] < 0.05 or len(zt) > 0.5 * max(len(pv), 1):
            print('  量程见底：断裂率 <0.05 或过半视角为 0。'
                  'P1 不能再用"绝对上升"表述，这个场景撑不起来。')
        else:
            print('  量程可用。P1 阈值建议按基线的相对量定，'
                  '例如上升 >= 基线的 50%%（即 %.4f）。' % (t['break_rate'] * 0.5))


def main():
    ap = argparse.ArgumentParser(description='自建数据集流水线体检')
    ap.add_argument('-s', '--source', required=True,
                    help='场景目录，如 data/selfcap/plant_F_pm')
    ap.add_argument('-m', '--model', default=None,
                    help='模型目录，如 output/sc_plantF_R0')
    ap.add_argument('--log', default=None, help='训练 log 路径')
    ap.add_argument('--geo', default=None, help='geo_metrics 输出的 json')
    ap.add_argument('--tail', type=int, default=25,
                    help='log 尾部打印行数')
    ap.add_argument('--out', default=None,
                    help='报告落盘路径，默认 results/diag_<场景名>.txt')
    args = ap.parse_args()

    name = os.path.basename(args.source.rstrip('/\\')) or 'scene'
    out = args.out or os.path.join(_ROOT, 'results', 'diag_%s.txt' % name)
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    tee = Tee(out)
    sys.stdout = tee
    try:
        print('体检脚本 selfcap_diag.py   场景:', args.source)
        if not os.path.isdir(args.source):
            print('场景目录不存在: %s' % args.source)
        else:
            n_in = check_frames(args.source)
            check_pose(args.source, n_in)

        if args.model:
            if os.path.isdir(args.model):
                check_ckpt(args.model)
            else:
                hr('C 存盘点')
                print('%s 不存在 -> 训练没产出任何东西。' % args.model)
            # log/geo 默认按模型名推，省得每次手写
            base = os.path.basename(args.model.rstrip('/\\'))
            log = args.log or os.path.join(_ROOT, 'results', base + '.log')
            geo = args.geo or os.path.join(_ROOT, 'results',
                                          base + '_geo.json')
            check_log(log, args.tail)
            check_geo(geo)
        print('\n体检结束。')
    finally:
        sys.stdout = tee.stdout
        tee.close()
    print('\n报告已写入 ->', out)
    print('把这个文件传回来即可，不用拷屏幕。')


if __name__ == '__main__':
    main()
