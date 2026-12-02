# -*- coding: utf-8 -*-
"""自建数据集体检：比对 COLMAP 模型注册帧 vs images/ vs input/。

用途：3DGS 训练报 FileNotFoundError: images\\s00_XXXX.jpg 时，
定位是"去畸变不完整"（images/ 缺帧但 input/ 有 -> --skip_sfm 重做即可）
还是"抽帧不完整"（input/ 也缺 -> 需重抽帧重重建）。

用法（远程）：
  python src\\check_selfcap.py data\\selfcap\\railing_A_am data\\selfcap\\plant_F_am
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from colmap_io import load_colmap_frames


def check(scene_dir):
    print('=' * 66)
    print('场景:', scene_dir)
    if not os.path.isdir(scene_dir):
        print('  [跳过] 目录不存在')
        return

    try:
        frames = load_colmap_frames(scene_dir, 'sparse/0')
    except Exception as e:
        print('  [错误] 读不到 sparse/0 模型: %s' % e)
        print('  -> COLMAP 重建本身没完成，需重跑 run_colmap.py（不带 --skip_sfm）')
        return
    reg = {f.name for f in frames}

    img_dir = os.path.join(scene_dir, 'images')
    in_dir = os.path.join(scene_dir, 'input')
    have_img = set(os.listdir(img_dir)) if os.path.isdir(img_dir) else set()
    have_in = set(os.listdir(in_dir)) if os.path.isdir(in_dir) else set()

    print('  模型注册帧 : %d' % len(reg))
    print('  images/    : %d 个文件' % len(have_img))
    print('  input/     : %d 个文件' % len(have_in))

    miss_img = sorted(reg - have_img)
    miss_in = sorted(reg - have_in)
    extra_img = sorted(have_img - reg)

    if not miss_img:
        print('  [OK] 模型引用帧在 images/ 里全部存在，可以直接训练。')
        if extra_img:
            print('  注：images/ 有 %d 个模型未引用的文件（不影响训练）'
                  % len(extra_img))
        return

    print('  [缺] images/ 缺 %d 帧，例如: %s'
          % (len(miss_img), ', '.join(miss_img[:5])))
    if not miss_in:
        print('  -> 缺的帧在 input/ 里都在 = 去畸变没跑完。')
        print('  -> 修复（不用重做 SfM，几分钟）:')
        print('     python src\\run_colmap.py -s %s --camera OPENCV --skip_sfm'
              % scene_dir)
    else:
        print('  [严重] 其中 %d 帧连 input/ 都没有，例如: %s'
              % (len(miss_in), ', '.join(miss_in[:5])))
        print('  -> 抽帧产物在 COLMAP 之后被改动过（重抽过帧/手动删过）。')
        print('  -> 修复: 重跑 extract_frames.py 后，重跑 run_colmap.py（不带 --skip_sfm）。')


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        check(os.path.abspath(d))


if __name__ == '__main__':
    main()
