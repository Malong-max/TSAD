"""方向一训练入口：官方 train.py 的薄包装，不修改官方文件。

设计原则：base 组走的是**完全未经修改的官方代码路径**，
ours 组只在 Scene 构建完成、致密化开始之前替换一个方法。
两组共用同一份仓库、同一条命令行，对比才没有隐藏变量。

用法（base 组，等价于直接跑 train.py）：
  python train_thin.py -s ../data/tandt/truck -m ../output/base_truck \
      --eval -r 2 --iterations 30000

用法（ours 组）：
  python train_thin.py -s ../data/tandt/truck -m ../output/ours_truck \
      --eval -r 2 --iterations 30000 --thin

消融（关掉某一项）：
  --thin --no_directional     只保留短轴、不做定向采样
  --thin --no_keep_short      只做定向采样、短轴仍然缩小
  --thin --thin_grad_scale 1.0  不降阈值
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)     # 官方模块
sys.path.insert(0, HERE)     # thin_gs / thin_split


def parse_thin_args():
    """先摘掉本脚本私有的参数，其余原样交给官方 train.py 的解析器"""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--thin', action='store_true',
                    help='启用细长结构感知致密化')
    ap.add_argument('--thin_ratio', type=float, default=3.0)
    ap.add_argument('--thin_grad_scale', type=float, default=0.6)
    ap.add_argument('--no_directional', action='store_true')
    ap.add_argument('--no_keep_short', action='store_true')
    known, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def patch_scene(cfg):
    """让 Scene 构造完成后自动安装细长致密化。

    比在 train.py 里插一行更稳：官方 training() 内部
    gaussians 是局部变量，外部拿不到；而 Scene.__init__
    结束时 gaussians 已经 create_from_pcd 完毕、尺度已初始化，
    正是安装的正确时机。
    """
    from scene import Scene
    import thin_gs

    orig_init = Scene.__init__

    def new_init(self, args, gaussians, *a, **kw):
        orig_init(self, args, gaussians, *a, **kw)
        thin_gs.install(gaussians,
                        thin_ratio=cfg.thin_ratio,
                        thin_grad_scale=cfg.thin_grad_scale,
                        directional=not cfg.no_directional,
                        keep_short=not cfg.no_keep_short)

    Scene.__init__ = new_init


def main():
    cfg = parse_thin_args()
    os.chdir(REPO)   # 官方 train.py 依赖相对路径（SIBR / lpips 权重）
    if cfg.thin:
        patch_scene(cfg)
        print('[train_thin] 模式 = ours（细长感知）')
    else:
        print('[train_thin] 模式 = base（官方原版，无任何改动）')
    import runpy
    runpy.run_path(os.path.join(REPO, 'train.py'), run_name='__main__')


if __name__ == '__main__':
    main()
