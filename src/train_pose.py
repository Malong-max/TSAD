"""方向 A 训练入口：官方 train.py 的薄包装，只在读完 COLMAP 后给位姿加噪。

base 组（--rot_deg 0 --trans_ratio 0）走的是完全未修改的官方路径，
所以 base 的 PSNR 可以直接和官方论文的 25.19 对齐。

用法（base）：
  python src/train_pose.py -s data/tandt/truck -m output/pose_r0 \
      --eval -r 1 --iterations 30000

用法（加噪，sigma=0.5 度 + 0.5% 场景半径）：
  python src/train_pose.py -s data/tandt/truck -m output/pose_rot0.5 \
      --eval -r 1 --iterations 30000 --rot_deg 0.5 --trans_ratio 0.005

注意：只给训练位姿加噪，测试位姿保持 GT（--noise_split all 可改），
否则 PSNR 下降里混了"渲染的不是同一个视角"这一项，与"场景被破坏"分不开。
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)


def parse_pose_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--rot_deg', type=float, default=0.0,
                    help='旋转噪声 sigma，单位度（se3 轴角各分量独立高斯）')
    ap.add_argument('--trans_ratio', type=float, default=0.0,
                    help='平移噪声 sigma，单位=场景半径的比例')
    ap.add_argument('--noise_seed', type=int, default=0)
    ap.add_argument('--noise_split', choices=['train', 'all'], default='train')
    ap.add_argument('--fix_norm', action='store_true',
                    help='归一化锁到干净位姿的值，用来拆归一化混淆')
    ap.add_argument('--bake', default=None,
                    help='pose_learned.json 路径，把学到的增量固化进位姿'
                         '后从头重训（E3 条件）')
    known, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def main():
    cfg = parse_pose_args()
    # -m 要在 chdir 之前解析出来，噪声统计写到模型目录里，便于事后核对
    dump = None
    for i, a in enumerate(sys.argv):
        if a in ('-m', '--model_path') and i + 1 < len(sys.argv):
            dump = os.path.abspath(
                os.path.join(sys.argv[i + 1], 'pose_noise.json'))
    bake = os.path.abspath(cfg.bake) if cfg.bake else None
    os.chdir(REPO)
    import pose_noise
    pose_noise.patch_colmap_reader(cfg.rot_deg, cfg.trans_ratio,
                                   cfg.noise_seed, cfg.noise_split, dump,
                                   fix_norm=cfg.fix_norm, bake=bake)
    tag = ('base（官方原版）' if cfg.rot_deg == 0 and cfg.trans_ratio == 0
           else 'rot={}deg trans={}R seed={}{}{}'.format(
               cfg.rot_deg, cfg.trans_ratio, cfg.noise_seed,
               ' +固定归一化' if cfg.fix_norm else '',
               ' +固化位姿(E3)' if bake else ''))
    print('[train_pose] 模式 = ' + tag)
    import runpy
    runpy.run_path(os.path.join(REPO, 'train.py'), run_name='__main__')


if __name__ == '__main__':
    main()
