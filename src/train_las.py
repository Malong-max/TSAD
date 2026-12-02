# -*- coding: utf-8 -*-
"""训练脚本：LAS 对比基线（官方 train.py 的薄包装）

与 train_combined.py 完全平行的姊妹脚本。区别只有两点：
  1. 安装的是 long_axis_split.patch_las，而不是 thin_combined.patch_combined
  2. 日志文件是 las_log.json，而不是 thin_combined_log.json

路径绝对化、数据源校验、chdir 到仓库目录、日志落盘这些逻辑**全部复用**
train_combined.py 的实现，不重写一遍。理由是对比实验最怕的不是 bug，
而是"两组用了略微不同的入口逻辑"——复用同一份代码能从结构上排除这类
隐藏变量，而不是靠人小心。

## 用法（在项目根目录 D:\\happy\\3DGS 下执行）

# LAS 对比基线
python src/train_las.py -s data/m360/bicycle -m output/B1_las_bicycle ^
    --ours_las --eval -r 4 --iterations 30000

# 先跑 smoke 观察高斯数增长（600 迭代会触发第一次致密化）
python src/train_las.py -s data/m360/bicycle -m output/_smoke_las ^
    --ours_las --eval -r 4 --iterations 700

# 显存放不下时才加预算约束（偏离原文协议，必须在论文里声明）
python src/train_las.py -s data/m360/bicycle -m output/B1_las_bicycle ^
    --ours_las --las_budget 4000000 --eval -r 4 --iterations 30000

## 验证方法真的生效（重要）

日志里必须出现这一行：
    [las][FIRST_FIRED] iter=500 n_split=... n_before=... n_after=...
如果整轮训练都没有这行，说明 LAS 未生效，本组结果与 A0 毫无区别，
实验作废。

## 与 A0/TSAD 的公平性

三组必须共用同一条命令行的其余部分：同一 -s、同一 -i、同一 -r、
同一 --iterations、同一 --data_device。只有 --ours_las / --ours_thin
这一个开关不同。任何一处不一致都会让对比失去意义。
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, 'gaussian-splatting')

# 必须在 import long_axis_split 之前把官方仓库加入搜索路径：
# patch_las 内部要 from scene.gaussian_model import ...
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from long_axis_split import parse_las_args, patch_las, STATE

# 复用 train_combined 的路径处理与数据校验逻辑（见本文件顶部说明）。
# import 它会自动把 REPO 与 HERE 加入 sys.path，无副作用。
from train_combined import absolutize_paths, find_value, check_source


def patch_scene(cfg):
    """让 Scene 构造完成后自动安装 LAS patch。

    时机与 train_combined 一致：Scene.__init__ 结束时 gaussians 已
    create_from_pcd 完毕、尺度已初始化，正是安装的正确时机。官方
    training() 内部 gaussians 是局部变量，外部拿不到，所以不能像
    在 train.py 里插一行那样做。
    """
    from scene import Scene
    orig_init = Scene.__init__

    def new_init(self, args, gaussians, *a, **kw):
        orig_init(self, args, gaussians, *a, **kw)
        patch_las(cfg)

    Scene.__init__ = new_init


def dump_log(model_path):
    """把 LAS 致密化日志写进模型目录。

    las_log 记录每次致密化的高斯数增长与 Rs/R0 实测比值。后者是关键
    证据：理论上 d=0.45 时 Rs/R0 应恒为 0.8930，若日志里偏离这个值，
    说明 LAS 算子没有按预期工作。
    """
    if not STATE['las_log']:
        print('[train_las] 警告：没有捕获到任何 LAS 致密化记录。'
              '方法可能未生效，请检查日志里是否有 FIRST_FIRED 这一行。')
        return
    try:
        os.makedirs(model_path, exist_ok=True)
        out = os.path.join(model_path, 'las_log.json')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump({'installed': STATE.get('installed', False),
                       'cfg': STATE.get('cfg', {}),
                       'final_iteration': STATE['iteration'],
                       'n_las_events': len(STATE['las_log']),
                       'las_log': STATE['las_log']},
                      f, indent=2, ensure_ascii=False)
        last = STATE['las_log'][-1]
        # 纯 ASCII 摘要行，便于在 GBK 控制台下也能可靠 grep
        print('[train_las][DUMP] installed={} n_las_events={} '
              'final_iter={} n_total={} Rs_over_R0={:.4f}'.format(
                  STATE.get('installed', False), len(STATE['las_log']),
                  STATE['iteration'], last.get('n_after', -1),
                  last.get('Rs_over_R0', float('nan'))))
        print('[train_las] LAS 日志 -> {}'.format(out))
        print('[train_las] LAS 触发 {} 次 | 末次 iter={} 高斯总数={}'.format(
            len(STATE['las_log']), STATE['iteration'], last.get('n_after', -1)))
    except Exception as e:
        print('[train_las] 日志写入失败（不影响训练结果）: {}'.format(e))


def main():
    cfg, remaining = parse_las_args()

    # 记住调用时的 cwd —— 相对路径必须按它解析，不能按 chdir 之后的 REPO
    orig_cwd = os.getcwd()
    remaining = absolutize_paths(remaining, orig_cwd)

    src = find_value(remaining, ('-s', '--source_path'))
    model_path = find_value(remaining, ('-m', '--model_path'))

    err = check_source(src)
    if err:
        print('[train_las] 数据检查失败: {}'.format(err))
        print('[train_las] 调用目录: {}'.format(orig_cwd))
        return 1

    print('[train_las] 调用目录 = {}'.format(orig_cwd))
    print('[train_las] 数据源   = {}'.format(src))
    print('[train_las] 输出目录 = {}'.format(
        model_path or '(官方默认 output/<random>)'))
    print('[train_las] 对比基线 = Long-Axis Split (Deng et al., '
          'CVPR 2026 Findings, arXiv:2508.12313)')

    # 官方 train.py 依赖仓库内相对路径（lpips 权重、SIBR 资源），必须切过去。
    # 路径已在上面绝对化，chdir 之后不会再受影响。
    os.chdir(REPO)

    if cfg['ours_las']:
        print('[train_las] 模式 = LAS（长轴分裂对比基线）')
        patch_scene(cfg)
    else:
        # 不传 --ours_las 时本脚本等价于 A0，但**不要这样用**：
        # A0 应由 train_combined.py 跑，保持"基线只有一个来源"。
        print('[train_las] 警告：未传 --ours_las，将走官方原版路径。'
              'A0 基线请统一用 train_combined.py 跑，避免两个入口。')

    sys.argv = ['train.py'] + remaining

    import runpy
    try:
        runpy.run_path(os.path.join(REPO, 'train.py'), run_name='__main__')
    finally:
        # 即使训练中途报错也尽量把已有日志落盘，便于诊断
        if cfg['ours_las'] and model_path:
            dump_log(model_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
