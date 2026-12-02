"""D3 角点与 D2 清晰度这两个代理量先查混杂，再用来筛场景。

两个疑点：
 1 corner 列大量重复 1447（=3000/2.0736）与 3255（=3000/0.9216），像是
   goodFeaturesToTrack 的 maxCorners=3000 被打满后除以百万像素数的结果。
   若成立，1080p 的角点密度上限就是 1447 < D3 门槛 1500，门槛不可达。
 2 am 是 1080p、noon 有 6 个被转码到 720p/544p。清晰度（Laplacian 方差）
   与角点密度都可能随分辨率系统性变化，那 am vs noon 的比较就无效 ——
   D1 选时段正要靠这两个量。

做法：同一段 1080p 视频，原生与降到 720p 各测一遍，分离"真实差异"
与"分辨率混杂"。角点再按 maxCorners=3000 / 50000 各测一遍。
"""
import os
import sys
import tempfile
import shutil
import numpy as np
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
ROOT = os.path.dirname(_HERE)
SRC = os.path.join(ROOT, 'data', 'video_myself_1001', '第二次修改')


def measure(gray, maxc):
    mp = gray.size / 1e6
    kp = cv2.goodFeaturesToTrack(gray, maxc, 0.01, 5)
    n = 0 if kp is None else len(kp)
    return (float(cv2.Laplacian(gray, cv2.CV_64F).var()), n / mp, n,
            n >= maxc)


def frames_of(vid, n=8):
    import extract_frames as EF
    import scene_profile as SP
    EF.FFMPEG, EF.FFPROBE = 'ffmpeg', 'ffprobe'
    tmp = tempfile.mkdtemp(prefix='cs_')
    old = SP.N_PROBE
    SP.N_PROBE = n
    try:
        fs = SP.probe_frames([vid], tmp, 'ffmpeg', 'ffprobe', None)
        return [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in fs], tmp
    finally:
        SP.N_PROBE = old


def run(tag, vid):
    gs, tmp = frames_of(vid)
    try:
        gs = [g for g in gs if g is not None]
        print('\n%s  %d 帧  %s' % (tag, len(gs), gs[0].shape if gs else '?'))
        print('  %-26s %9s %9s %8s %6s'
              % ('设置', '清晰度中位', '角点/Mpx', '角点数', '打满'))
        for lbl, scale, maxc in (('原生 maxc=3000', 1.0, 3000),
                                 ('原生 maxc=50000', 1.0, 50000),
                                 ('降到720p maxc=3000', None, 3000),
                                 ('降到720p maxc=50000', None, 50000)):
            rs = []
            for g in gs:
                im = g if scale == 1.0 else cv2.resize(
                    g, (1280, 720), interpolation=cv2.INTER_AREA)
                rs.append(measure(im, maxc))
            sh = float(np.median([r[0] for r in rs]))
            cd = float(np.median([r[1] for r in rs]))
            cn = float(np.median([r[2] for r in rs]))
            sat = sum(r[3] for r in rs)
            print('  %-26s %9.0f %9.0f %8.0f %4d/%d'
                  % (lbl, sh, cd, cn, sat, len(rs)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    pairs = [
        ('plant_F_am   (1080p 17.9Mbps)', 'plant_F/am/plant_F_am_20261001.mp4'),
        ('plant_F_noon ( 720p  2.5Mbps)',
         'plant_F/noon/plant_F_noon_20261001.mp4'),
        ('railing_A_am (1080p 19.5Mbps)',
         'railing_A/am/railing_A_am_20261001.mp4'),
    ]
    for tag, rel in pairs:
        p = os.path.join(SRC, rel)
        if os.path.isfile(p):
            run(tag, p)
        else:
            print('缺文件:', p)


if __name__ == '__main__':
    main()
