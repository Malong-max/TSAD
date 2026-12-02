# -*- coding: utf-8 -*-
"""场景画像：只测**数据侧**属性，用于在跑方法之前定入选标准。

为什么必须是数据侧：看到方法结果再决定留哪些场景，就是 cherry-pick，
审稿人问"为什么是这几个场景"答不上数据理由就是致命伤。这里测的全部是
GT 图像本身的性质，与任何模型、任何方法无关，所以入选标准可以跑前公布、
对所有场景一视同仁。

顺带解决一个已知混淆：之前"细长 vs 直边"的差值在三个场景上方向不一致
（truck 细长差 4.2 点、zither 差 1.7 点、plant_F 细长反而好 8.6 点），
根因是 LSD 划出的"孤立细线"多为高对比度，而"大物体直边"混了低对比度的
墙面家具边界 —— 差值测的是对比度不是结构尺度。所以这里把**宽度**和
**对比度**分开量，让分层分析有依据。

测五项：
  P1 细长线段密度   条/视角。太少则这个场景做不了细长结构的立论。
  P2 细长结构宽度   像素。真正的细结构应 <=6px；粗的就是"宽直边"，
                    跟 truck 一个毛病，3DGS 本来就能重建好。
  P3 细长区对比度   与 P2 解耦，供分层分析用。
  P4 清晰度         Laplacian 方差。糊了则 COLMAP 和 3DGS 都会差。
  P5 角点密度       Shi-Tomasi。太低则 COLMAP 注册不上。

不需要 COLMAP、不需要训练、不需要 GPU。直接从 mp4 抽十几帧来测，
几十秒一个场景，所以可以先把 13 个候选场景全过一遍再决定跑哪些。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

# ---- 入选标准（跑方法之前写死，不许事后改）----
#
# C1 换过一次单位，原因记在这里：原版是"细长线段 ≥15 条/视角"，建在 LSD
# 检测之上。后来查明 LSD 在这个尺度下根本检不出 1-2 px 的细结构（默认
# scale=0.8 的降采样预滤波把它们抹平了），检出的"细长线段"全是门框和桌沿，
# 那条标准量的东西不存在。改用逐像素脊检测后，单位只能是"占全帧像素百分比"。
#
# 新阈值不是从任何场景的得分反推的，是从**测量精度**推的：细长区域指标按视角
# 计算，希望 recall 变化 1% 至少对应 10 个像素，才高于像素级噪声，
# 即每视角至少 1000 个细长像素。本批素材单帧 608x1080 = 0.657 Mpx，
# 1000 / 656640 = 0.152%，取 0.15%。
C1_MIN_THIN_PCT = 0.15  # 细长脊像素占全帧百分比，下限
C2_MAX_WIDTH = 6.0      # 细长结构宽度中位数 像素，上限
C3_MIN_SHARP = 60.0     # Laplacian 方差下限，低于此为明显模糊
C4_MIN_CORNER = 300.0   # 每百万像素角点数下限，低于此 COLMAP 易失败
N_PROBE = 12            # 每个场景取样帧数


def hr(t):
    print('\n' + '=' * 68)
    print(t)
    print('=' * 68)


def probe_frames(vids, tmp, ffmpeg, ffprobe, crop):
    """从视频里均匀取 N_PROBE 帧到临时目录。

    按时长把配额分给各段，避免全取自第一段 —— 手持拍摄的头几秒
    常有起步抖动，只看开头会低估清晰度。
    """
    import extract_frames as EF
    EF.FFMPEG, EF.FFPROBE = ffmpeg, ffprobe
    durs = [max(float(EF.probe(v, 'stream=duration') or 0), 0.1) for v in vids]
    tot = sum(durs)
    out = []
    for i, (v, d) in enumerate(zip(vids, durs)):
        k = max(int(round(N_PROBE * d / tot)), 1)
        for j in range(k):
            ts = d * (j + 0.5) / k
            p = os.path.join(tmp, 'p%02d_%02d.jpg' % (i, j))
            vf = ['crop=' + crop] if crop else []
            cmd = [ffmpeg, '-v', 'error', '-ss', '%.2f' % ts, '-i', v,
                   '-frames:v', '1', '-qscale:v', '2']
            if vf:
                cmd += ['-vf', ','.join(vf)]
            cmd += ['-y', p]
            subprocess.run(cmd, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            if os.path.isfile(p):
                out.append(p)
    return out


def profile_scene(name, vids, ffmpeg, ffprobe):
    """测一个场景的五项属性，返回 dict。"""
    import cv2
    import extract_frames as EF
    import ridge_thin as RT
    EF.FFMPEG, EF.FFPROBE = ffmpeg, ffprobe
    # 不再用 LSD + split_thin_vs_edge。
    # LSD 默认 scale=0.8 先做高斯降采样预滤波，1-2 px 宽的线在那一步就被抹平，
    # 只有十几像素宽的强阶跃边缘能活下来 —— 上一轮把门框、桌沿、收纳箱边
    # 当成"细长结构"，而古筝琴弦一根都没检出，根子在这里。
    # 改用 Hessian 脊线 + 横向极值判别，见 ridge_thin 模块头部说明。
    k_sigma, _ = RT.calibrate()

    longest = max(vids, key=lambda v: float(EF.probe(v, 'stream=duration')
                                            or 0))
    crop = EF.detect_crop(longest)
    tmp = tempfile.mkdtemp(prefix='prof_')
    try:
        fs = probe_frames(vids, tmp, ffmpeg, ffprobe, crop)
        if not fs:
            return {'scene': name, 'error': '抽帧失败'}
        n_thin, n_edge, wid, con, sharp, corner = [], [], [], [], [], []
        shape = None
        for p in fs:
            im = cv2.imread(p)
            if im is None:
                continue
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            shape = gray.shape
            tm, wpx, rr = RT.thin_mask(gray, k_sigma, max_width=C2_MAX_WIDTH)
            em = RT.edge_mask(gray, r=rr)
            # 单位从"条/视角"改成"占全帧像素百分比"：脊检测是逐像素的，
            # 不再有线段这个中间物。
            n_thin.append(100.0 * float(tm.mean()))
            n_edge.append(100.0 * float(em.mean()))
            if tm.any():
                wid.extend(wpx[tm].tolist())
                con.extend(rr['ridgeness'][tm].tolist())
            sharp.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            # maxCorners 原为 3000，在 1920x1080 上 12/12 帧全部打满，corner_med
            # 退化成 3000/Mpx 这个常数（1080p 恒为 1447、720p 恒为 3255），
            # 等于在测分辨率而不是角点密度 —— 而 D3 门槛 1500 > 1447，
            # 1080p 场景数学上不可能通过。旧数据集 608x1080 竖拍只有 0.66 Mpx，
            # 饱和上限 4566 远高于门槛，所以上一轮没暴露（railing_A_am 已 7/8 打满）。
            # 提到 50000 后实测无一帧打满，真实值 2284~7573。
            kp = cv2.goodFeaturesToTrack(gray, 50000, 0.01, 5)
            mp = gray.size / 1e6
            corner.append((0 if kp is None else len(kp)) / mp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    def med(a):
        return float(np.median(a)) if len(a) else float('nan')
    return {
        'scene': name, 'n_clips': len(vids), 'n_probe': len(fs),
        'size': '%dx%d' % (shape[1], shape[0]) if shape else '?',
        'crop': crop,
        'thin_pct': float(np.mean(n_thin)) if n_thin else 0.0,
        'thin_pct_min': float(np.min(n_thin)) if n_thin else 0.0,
        'edge_pct': float(np.mean(n_edge)) if n_edge else 0.0,
        'k_sigma': k_sigma,
        'width_med': med(wid), 'width_p25': float(np.percentile(wid, 25))
        if len(wid) else float('nan'),
        'n_width_samples': len(wid),
        'contrast_med': med(con),
        'sharp_med': med(sharp), 'corner_med': med(corner),
    }


def verdict(r):
    """按跑前写死的四条标准判入选。返回 (是否入选, 未过的条目)。"""
    bad = []
    if not (r.get('thin_pct', 0) >= C1_MIN_THIN_PCT):
        bad.append('C1 细长像素占比 %.3f%% < %.2f%%'
                   % (r.get('thin_pct', 0), C1_MIN_THIN_PCT))
    # 最差视角也要够：整段里若有视角细长结构几乎为零，那些视角的指标是噪声。
    if not (r.get('thin_pct_min', 0) >= 0.5 * C1_MIN_THIN_PCT):
        bad.append('C1 最差视角细长占比 %.3f%% < %.3f%%'
                   % (r.get('thin_pct_min', 0), 0.5 * C1_MIN_THIN_PCT))
    # C2 宽度判据已于 2026-09-29 撤销（docs/thin_absolute.md）：width_med 是
    # sigma 网格 argmax，38 个场景只有 3 个取值，没有亚网格分辨率，且中位数
    # 由占多数的木纹类纹理脊决定而非目标物体。上一轮它恰好没排除任何场景，
    # 所以旧结果不受影响；但留着会在新数据上造成错误排除。
    # width_med 仍在报告里打印，只是不参与判定。
    if not (r.get('sharp_med', 0) >= C3_MIN_SHARP):
        bad.append('C3 清晰度 %.0f < %.0f（模糊）'
                   % (r.get('sharp_med', 0), C3_MIN_SHARP))
    if not (r.get('corner_med', 0) >= C4_MIN_CORNER):
        bad.append('C4 角点密度 %.0f < %.0f（COLMAP 易失败）'
                   % (r.get('corner_med', 0), C4_MIN_CORNER))
    return (not bad), bad


def report(recs):
    hr('场景画像汇总（按细长宽度中位数排序，越小越是真细结构）')
    ok = [r for r in recs if 'error' not in r]
    ok.sort(key=lambda r: (r['width_med'] if r['width_med'] ==
                           r['width_med'] else 1e9))
    print('%-22s %8s %8s %7s %6s %6s %7s %7s %6s' %
          ('场景', '细长%', '最差视角', '边缘%', '宽度', '宽p25',
           '脊显著', '清晰度', '角点'))
    for r in ok:
        print('%-22s %8.3f %8.3f %7.3f %6.2f %6.2f %7.3f %7.0f %6.0f' %
              (r['scene'], r['thin_pct'], r['thin_pct_min'], r['edge_pct'],
               r['width_med'], r['width_p25'], r['contrast_med'],
               r['sharp_med'], r['corner_med']))
    for r in recs:
        if 'error' in r:
            print('%-22s 失败: %s' % (r['scene'], r['error']))

    hr('入选判定（标准跑前写死于 docs/thin_absolute.md）')
    picked = []
    for r in ok:
        good, bad = verdict(r)
        if good:
            picked.append(r['scene'])
            print('[入选] %-20s 宽度 %.1f px' % (r['scene'], r['width_med']))
        else:
            print('[排除] %-20s %s' % (r['scene'], '；'.join(bad)))
    print('\n入选 %d / %d 个场景：%s' % (len(picked), len(ok),
                                        ' '.join(picked)))
    print('\n注意：入选标准只看数据属性，与方法结果无关。分层报告时'
          '按"宽度中位数"分组，不按胜负分组。')
    return picked


def main():
    ap = argparse.ArgumentParser(description='场景数据属性画像')
    ap.add_argument('--src', required=True, help='视频根目录')
    ap.add_argument('--scene', default=None, help='只测这个场景；省略则全测')
    ap.add_argument('--ffmpeg', default='ffmpeg')
    ap.add_argument('--ffprobe', default='ffprobe')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    out = args.out or os.path.join(_ROOT, 'results', 'scene_profile.txt')
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    from selfcap_diag import Tee
    import extract_frames as EF
    ff = EF.need_exe(args.ffmpeg, '把 ffmpeg 的 bin 目录加进 PATH，'
                                  '或用 --ffmpeg 指路径')
    fp = EF.need_exe(args.ffprobe, '同上，--ffprobe 指路径')

    tee = Tee(out)
    sys.stdout = tee
    try:
        print('场景画像 scene_profile.py   源:', args.src)
        print('标准: C1 细长像素>=%.2f%%  C2 宽度<=%.0fpx  '
              'C3 清晰度>=%.0f  C4 角点>=%.0f'
              % (C1_MIN_THIN_PCT, C2_MAX_WIDTH, C3_MIN_SHARP, C4_MIN_CORNER))
        print('检测: Hessian 脊线 + 横向极值判别（不用 LSD，理由见 ridge_thin.py）')
        scenes = ([args.scene] if args.scene else
                  sorted(d for d in os.listdir(args.src)
                         if os.path.isdir(os.path.join(args.src, d))))
        recs = []
        n_vid = 0
        for sc in scenes:
            d = os.path.join(args.src, sc)
            # 目录布局是 场景/时段/*.mp4，时段取子目录名 —— 不从文件名猜，
            # 文件名里的 am/pm 子串不可靠（如 plant_F_2_am_...）。
            # 一个时段一个场景：3DGS 假设光照恒定，不同时段不能混。
            by = {}
            for pr in sorted(os.listdir(d)):
                pd = os.path.join(d, pr)
                if not os.path.isdir(pd):
                    continue
                vs = sorted(os.path.join(pd, f) for f in os.listdir(pd)
                            if f.lower().endswith(('.mp4', '.mov')))
                if vs:
                    by[pr] = vs
                    n_vid += len(vs)
            if not by:
                print('\n--- %s 跳过：%s 下没有 时段/*.mp4' % (sc, d))
            # 同一时段内若混了不同有效画幅，必须拆开画像。profile_scene 只按
            # 最长片段探一次 crop，混批时会把全画幅套到竖拍片段上，抽出的帧
            # 带大片黑边，thin_pct / sharp / corner 全被稀释。
            # 实例：plant_F 三个时段都混了 20260926 竖拍（608x1080）与
            # 20261001 横拍（1920x1080 或 1280x720）。
            split = {}
            for pr, vids in sorted(by.items()):
                groups = {}
                for v in vids:
                    c = EF.detect_crop(v) or 'none'
                    groups.setdefault(c, []).append(v)
                if len(groups) == 1:
                    split[pr] = vids
                else:
                    for c, vs in sorted(groups.items()):
                        wh = ('%sx%s' % tuple(c.split(':')[:2])
                              if c != 'none' else 'raw')
                        split['%s@%s' % (pr, wh)] = vs
                    print('\n!! %s/%s 混了 %d 种有效画幅，已拆成 %s'
                          % (sc, pr, len(groups),
                             ' / '.join(sorted('%s@%s' % (pr, (
                                 '%sx%s' % tuple(c.split(':')[:2])
                                 if c != 'none' else 'raw'))
                                 for c in groups))), flush=True)
            by = split

            for pr, vids in sorted(by.items()):
                tag = '%s_%s' % (sc, pr)
                print('\n--- %s (%d 段)' % (tag, len(vids)), flush=True)
                try:
                    r = profile_scene(tag, vids, ff, fp)
                except Exception as e:
                    r = {'scene': tag, 'error': '%s: %s'
                         % (type(e).__name__, e)}
                if 'error' in r:
                    print('  失败:', r['error'])
                else:
                    print('  细长 %.3f%%(最差视角%.3f%%) 边缘 %.3f%% '
                          '宽度中位 %.2f px 脊显著 %.3f 清晰度 %.0f 角点 %.0f'
                          % (r['thin_pct'], r['thin_pct_min'], r['edge_pct'],
                             r['width_med'], r['contrast_med'],
                             r['sharp_med'], r['corner_med']))
                recs.append(r)
        print('\n扫到 %d 个场景目录，%d 个时段分组，%d 个视频文件。'
              % (len(scenes), len(recs), n_vid))
        if not recs:
            print('一个视频都没找到。期望的布局是：')
            print('  %s\\<场景>\\<时段>\\*.mp4' % args.src)
            print('实际 --src 下的内容:', scenes[:15])
        picked = report(recs)
        with open(out.replace('.txt', '.json'), 'w', encoding='utf-8') as f:
            json.dump({'criteria': {'C1': C1_MIN_THIN_PCT, 'C2': C2_MAX_WIDTH,
                                    'C3': C3_MIN_SHARP, 'C4': C4_MIN_CORNER},
                       'picked': picked, 'scenes': recs}, f,
                      ensure_ascii=False, indent=2)
    finally:
        sys.stdout = tee.stdout
        tee.close()
    print('\n报告 ->', out)
    print('数据 ->', out.replace('.txt', '.json'))


if __name__ == '__main__':
    main()
