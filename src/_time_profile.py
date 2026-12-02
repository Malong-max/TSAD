"""scene_profile 每序列 10 分钟，分步计时找慢在哪一步，不靠猜。"""
import os
import sys
import time
import tempfile
import shutil

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
VID = sys.argv[1] if len(sys.argv) > 1 else (
    'data/video_myself_1001/第二次修改/railing_A/am/railing_A_am_20261001.mp4')


def main():
    import cv2
    import numpy as np
    import extract_frames as EF
    import ridge_thin as RT
    import scene_profile as SP
    EF.FFMPEG, EF.FFPROBE = 'ffmpeg', 'ffprobe'
    root = os.path.dirname(_HERE)
    vid = VID if os.path.isabs(VID) else os.path.join(root, VID)
    print('视频:', os.path.basename(vid))

    t = time.time()
    k_sigma, _ = RT.calibrate()
    t_cal = time.time() - t
    print('calibrate        %6.1f s   (每场景一次)' % t_cal)

    t = time.time()
    crop = EF.detect_crop(vid)
    t_crop = time.time() - t
    print('detect_crop      %6.1f s   crop=%s' % (t_crop, crop))

    tmp = tempfile.mkdtemp(prefix='tp_')
    try:
        t = time.time()
        fs = SP.probe_frames([vid], tmp, 'ffmpeg', 'ffprobe', crop)
        t_probe = time.time() - t
        print('probe_frames     %6.1f s   %d 帧 (%.1f s/帧)'
              % (t_probe, len(fs), t_probe / max(len(fs), 1)))

        im = cv2.imread(fs[0])
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        print('帧尺寸:', gray.shape)

        t = time.time()
        tm, wpx, rr = RT.thin_mask(gray, k_sigma, max_width=6.0)
        t_thin = time.time() - t
        t = time.time()
        em = RT.edge_mask(gray, r=rr)
        t_edge = time.time() - t
        t = time.time()
        sh = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        t_lap = time.time() - t
        t = time.time()
        kp = cv2.goodFeaturesToTrack(gray, 3000, 0.01, 5)
        t_corner = time.time() - t
        print('thin_mask        %6.1f s   (x%d 帧 = %.0f s)'
              % (t_thin, len(fs), t_thin * len(fs)))
        print('edge_mask        %6.1f s   (x%d 帧 = %.0f s)'
              % (t_edge, len(fs), t_edge * len(fs)))
        print('Laplacian        %6.1f s' % t_lap)
        print('goodFeatures     %6.1f s' % t_corner)
        per_frame = t_thin + t_edge + t_lap + t_corner
        total = t_cal + t_crop + t_probe + per_frame * len(fs)
        print('-' * 52)
        print('单序列预估       %6.1f s = %.1f min' % (total, total / 60))
        print('  其中 ffmpeg    %6.1f s (%.0f%%)'
              % (t_crop + t_probe, 100 * (t_crop + t_probe) / total))
        print('  其中 脊检测    %6.1f s (%.0f%%)'
              % ((t_thin + t_edge) * len(fs),
                 100 * (t_thin + t_edge) * len(fs) / total))
        print('22 序列预估      %6.1f min' % (total * 22 / 60))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
