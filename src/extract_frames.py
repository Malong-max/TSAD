# -*- coding: utf-8 -*-
"""从自建数据集的 mp4 抽帧，产出 COLMAP/3DGS 需要的 <scene>/input/ 目录。

只抽单个时段（am/noon/pm 之一）。**不合并时段** —— am/noon/pm 是同一地点
不同光照，3DGS 假设光照恒定，混进来会引入与细长结构无关的误差，污染判据。

同一时段内的多个 mp4 视为同一场景的多次绕行，合并抽帧。文件名带段号前缀
保证跨段不重名，且排序后同一段的帧连续（COLMAP 的 sequential matcher 需要）。

用法：
  python src/extract_frames.py --src data/video_myself/video_myself \
      --scene railing_A --period am --out data/selfcap --fps 2
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from collections import Counter

# 外部程序名，可被 --ffmpeg / --ffprobe 覆盖
FFMPEG = 'ffmpeg'
FFPROBE = 'ffprobe'


def need_exe(name, hint):
    """确认外部程序可调用，否则给出能照着做的提示再退出。

    subprocess 找不到程序时抛的是 FileNotFoundError: [WinError 2]，
    堆栈里只有 CreateProcess，看不出缺的是哪个程序 —— 所以这里提前拦。
    """
    p = shutil.which(name)
    if p:
        return p
    sys.exit('找不到 %s。%s' % (name, hint))


def probe(path, key):
    """取视频某个属性，失败返回 None。"""
    cmd = [FFPROBE, '-v', 'error', '-select_streams', 'v:0',
           '-show_entries', key, '-of', 'csv=p=0', path]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        return out.decode('utf-8', 'ignore').strip().split('\n')[0].strip()
    except Exception:
        return None


def detect_crop(video, probe_frames=20, skip=1.0):
    """检测黑边，返回 'w:h:x:y' 或 None。

    自建数据是手机竖拍后被填充成 1920x1080 的，左右各约 656px 纯黑。
    黑边必须裁掉：它会让 COLMAP 的焦距/主点估计偏掉（主点被推到画面中心
    而真实主点在有效画面中心），而且 3DGS 会花容量去拟合黑色区域。
    """
    cmd = [FFMPEG, '-ss', str(skip), '-i', video,
           '-vf', 'cropdetect=24:2:0', '-frames:v', str(probe_frames),
           '-f', 'null', '-']
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=120)
        txt = p.stdout.decode('utf-8', 'ignore')
    except Exception:
        return None
    vals = re.findall(r'crop=(\d+:\d+:\d+:\d+)', txt)
    if not vals:
        return None
    # 取众数，避免个别帧全黑导致的异常检测
    return Counter(vals).most_common(1)[0][0]


def extract_one(video, out_dir, tag, fps, width, crop=None, quality=2):
    """抽一段视频的帧。返回该段产出的帧数。

    -qscale:v 2 是 mjpeg 的高质量档（1 最好但文件大一倍，视觉无差别）。
    细长结构对压缩伪影敏感，不能用默认的 qscale。
    滤镜顺序必须 crop 在 scale 之前，否则缩放会把黑边糊进有效像素。
    """
    pat = os.path.join(out_dir, '%s_%%04d.jpg' % tag)
    vf = ['fps=%g' % fps]
    if crop:
        vf.append('crop=%s' % crop)
    if width:
        vf.append('scale=%d:-2' % width)
    cmd = [FFMPEG, '-v', 'error', '-y', '-i', video,
           '-vf', ','.join(vf), '-qscale:v', str(quality), pat]
    subprocess.check_call(cmd)
    return len(glob.glob(os.path.join(out_dir, '%s_*.jpg' % tag)))


def main():
    ap = argparse.ArgumentParser(description='自建数据集抽帧')
    ap.add_argument('--src', required=True, help='video_myself 根目录')
    ap.add_argument('--scene', required=True, help='场景名，如 railing_A')
    ap.add_argument('--period', default='am', choices=['am', 'noon', 'pm'])
    ap.add_argument('--out', default='data/selfcap', help='输出根目录')
    ap.add_argument('--fps', type=float, default=2.0, help='抽帧率')
    ap.add_argument('--width', type=int, default=0,
                    help='0=裁边后的原始宽度(608)；需要降采样时再设')
    ap.add_argument('--no_crop', action='store_true',
                    help='不自动裁黑边（默认裁，自建数据是竖拍填充成 1080p 的）')
    ap.add_argument('--tag', default=None,
                    help='输出目录名，默认 <scene>_<period>。场景名带空格时'
                         '（如 "Maintenance area_N"）指定无空格短名，'
                         '免得后续每条命令都要加引号')
    ap.add_argument('--match_crop', default=None, metavar='WxH',
                    help='同一时段混了不同画幅时，只取有效画幅为 WxH 的片段，'
                         '如 1920x1080。不指定则遇到混批直接报错。')
    ap.add_argument('--ffmpeg', default='ffmpeg',
                    help='ffmpeg 路径，不在 PATH 上时写全路径')
    ap.add_argument('--ffprobe', default='ffprobe',
                    help='ffprobe 路径，不在 PATH 上时写全路径')
    args = ap.parse_args()

    global FFMPEG, FFPROBE
    FFMPEG = need_exe(
        args.ffmpeg,
        '装 ffmpeg 并加进 PATH：https://www.gyan.dev/ffmpeg/builds/ 下 '
        'release-essentials 压缩包，解压后把里面的 bin 目录加进 PATH。\n'
        '或者不改 PATH，直接指路径：'
        r'--ffmpeg D:\ffmpeg\bin\ffmpeg.exe --ffprobe D:\ffmpeg\bin\ffprobe.exe')
    FFPROBE = need_exe(args.ffprobe, '它和 ffmpeg 在同一个 bin 目录里。')

    vdir = os.path.join(args.src, args.scene, args.period)
    if not os.path.isdir(vdir):
        sys.exit('没有这个目录：%s' % vdir)
    vids = sorted(glob.glob(os.path.join(vdir, '*.mp4')))
    if not vids:
        sys.exit('%s 下没有 mp4' % vdir)

    out_dir = os.path.join(args.out, args.tag or '%s_%s' % (args.scene,
                                                            args.period),
                           'input')
    os.makedirs(out_dir, exist_ok=True)
    old = glob.glob(os.path.join(out_dir, '*.jpg'))
    for f in old:
        os.remove(f)
    if old:
        print('清掉了 %d 张旧帧' % len(old))

    # 混批保护：同一时段里若各片段的有效画幅不一致，就不能套同一个 crop。
    # 实例：plant_F/am 混了 20260926 的竖拍（608:1080:656:0，1920x1080 画框
    # 左右各 656px 黑边）与 20261001 的横拍（1920:1080:0:0）。按最长视频探出
    # 的全画幅去裁竖拍片段，抽出的帧会带大片黑边；黑边区无特征，COLMAP 要在
    # 内参不一致的混合画幅上做 SfM，注册会失败或畸变。宁可报错也不要静默跑。
    if not args.no_crop and len(vids) > 1:
        crops = {}
        for v in vids:
            crops.setdefault(detect_crop(v) or 'none', []).append(v)
        if args.match_crop and len(crops) > 1:
            want = args.match_crop.lower().replace('*', 'x')
            keep = [v for c, vs in crops.items() for v in vs
                    if c != 'none' and '%sx%s' % tuple(c.split(':')[:2]) == want]
            if not keep:
                sys.exit('没有有效画幅为 %s 的片段，实际有：%s'
                         % (args.match_crop,
                            ', '.join('%sx%s' % tuple(c.split(':')[:2])
                                      for c in crops if c != 'none')))
            print('按 --match_crop %s 选中 %d/%d 段'
                  % (args.match_crop, len(keep), len(vids)))
            vids = sorted(keep)
            crops = {c: vs for c, vs in crops.items() if set(vs) & set(keep)}
        if len(crops) > 1:
            crops = {c: [os.path.basename(v) for v in vs]
                     for c, vs in crops.items()}
            print('同一时段内有效画幅不一致，拒绝混合抽帧：')
            for c, fs in sorted(crops.items()):
                print('  crop=%-20s %d 段  %s' % (c, len(fs), ', '.join(fs)))
            sys.exit('用 --match_crop WxH 选定一种画幅（如 --match_crop 1920x1080），'
                     '或把另一批素材移到别的场景目录。')

    crop = None
    if not args.no_crop:
        # 用最长的那段探黑边：短视频可能整段都在运动模糊或过曝，
        # cropdetect 会给出偏小的有效区域
        longest = max(vids, key=lambda v: float(probe(v, 'stream=duration')
                                               or 0))
        crop = detect_crop(longest)
        if crop:
            w, h, x, y = (int(t) for t in crop.split(':'))
            src_wh = probe(vids[0], 'stream=width,height') or '?'
            print('检出黑边，裁剪 %s（源 %s -> 有效 %dx%d，探测自 %s）'
                  % (crop, src_wh, w, h, os.path.basename(longest)))
        else:
            print('未检出黑边，按原样抽帧')

    total = 0
    for i, v in enumerate(vids):
        dur = probe(v, 'stream=duration')
        n = extract_one(v, out_dir, 's%02d' % i, args.fps, args.width, crop)
        got = n - total
        total = n
        print('  段%02d %-42s %5ss -> %3d 帧'
              % (i, os.path.basename(v), dur[:5] if dur else '?', got))

    wh = probe(vids[0], 'stream=width,height')
    print('-' * 60)
    print('场景 %s_%s：%d 段视频，共 %d 帧，源分辨率 %s，裁剪 %s'
          % (args.scene, args.period, len(vids), total, wh, crop or '无'))
    print('输出 -> %s' % out_dir)
    if total < 80:
        print('警告：只有 %d 帧，COLMAP 可能重建失败或位姿很差。'
              '考虑提高 --fps' % total)
    if total > 400:
        print('提示：%d 帧偏多，COLMAP 会很慢。考虑降低 --fps' % total)


if __name__ == '__main__':
    main()
