# -*- coding: utf-8 -*-
"""训练脚本：细长结构感知自适应致密化（组合 patch）

官方 train.py 的薄包装，不修改任何官方文件。base 组走完全未经修改的官方
代码路径；ours 组只在 Scene 构建完成、致密化开始之前替换三个方法。两组
共用同一份仓库、同一条命令行，对比才没有隐藏变量。

## 用法（在项目根目录 D:\\happy\\3DGS 下执行）

# A3 完整方法：逐高斯阈值 + 细长降阈 + 定向分裂 + 尺度保留
python src/train_combined.py -s data/m360/bicycle -m output/ours_bicycle ^
    --ours_thin --eval -r 2 --iterations 30000

# A0 基线：原版 3DGS，不安装任何 patch
python src/train_combined.py -s data/m360/bicycle -m output/base_bicycle ^
    --eval -r 2 --iterations 30000

# A1 消融：只有逐高斯阈值（关闭细长降阈与定向分裂）
python src/train_combined.py -s data/m360/bicycle -m output/ad_bicycle ^
    --ours_thin --thin_grad_scale 1.0 --no_directional --no_keep_short ^
    --eval -r 2 --iterations 30000

# A2 消融：只有细长感知（关闭逐高斯阈值）
python src/train_combined.py -s data/m360/bicycle -m output/ts_bicycle ^
    --ours_thin --ad_gamma 0 --eval -r 2 --iterations 30000

路径既可写相对（相对**调用时的当前目录**），也可写绝对，两者都支持。

## 验证方法真的生效（重要）

日志里必须出现这一行：
    [thin_combined] 首次生效 iter=500 | 分裂 ... 个（其中细长 ...）
如果整轮训练都没有这行，说明方法未生效（ad_start 大于总迭代数，或
--ours_thin 漏传），此时 ours 组的结果与 base 组毫无区别，实验作废。
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, 'gaussian-splatting')

# 必须在 import thin_combined 之前把官方仓库加入搜索路径：
# patch_combined 内部要 from scene.gaussian_model import ...
# 顺序错了会 ModuleNotFoundError
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from thin_combined import parse_combined_args, patch_combined, STATE

# 这几个官方参数接收的是**文件系统路径**，需要按原始 cwd 绝对化。
# 其余参数（-r / -i / --iterations / --eval 等）不含路径，原样透传。
PATH_FLAGS = ('-s', '--source_path', '-m', '--model_path',
              '-d', '--depths', '--start_checkpoint')


def absolutize_paths(argv, base_cwd):
    """把路径类参数按 base_cwd 解析成绝对路径。

    为什么必须在 os.chdir(REPO) 之前做：官方 train.py 依赖仓库内的相对
    资源（lpips 权重、SIBR 配置），所以训练进程必须切到 REPO 执行；但用户
    传入的数据/输出路径是相对项目根目录的。若先 chdir 再解析，
    `data/tandt/truck` 会变成 `gaussian-splatting/data/tandt/truck`，
    Scene 找不到 sparse/ 而抛出 "Could not recognize scene type!"。

    支持 `-s path` 与 `--source_path=path` 两种写法。
    """
    out = []
    i = 0
    while i < len(argv):
        a = argv[i]

        # 形式一：--flag=value
        hit = None
        for flag in PATH_FLAGS:
            if a.startswith(flag + '='):
                hit = flag
                break
        if hit is not None:
            key, val = a.split('=', 1)
            out.append('{}={}'.format(
                key, val if os.path.isabs(val)
                else os.path.abspath(os.path.join(base_cwd, val))))
            i += 1
            continue

        # 形式二：--flag value
        if a in PATH_FLAGS and i + 1 < len(argv):
            val = argv[i + 1]
            out.append(a)
            # --depths 可能传空字符串表示不用深度监督，不要把它变成 cwd
            out.append(val if (os.path.isabs(val) or val == '')
                       else os.path.abspath(os.path.join(base_cwd, val)))
            i += 2
            continue

        out.append(a)
        i += 1
    return out


def find_value(argv, flags):
    """从 argv 里取出某个 flag 的值，取不到返回 None"""
    for i, a in enumerate(argv):
        for flag in flags:
            if a == flag and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(flag + '='):
                return a.split('=', 1)[1]
    return None


def check_source(src):
    """提前校验数据目录，给出可操作的报错，而不是让 Scene 抛裸 assert"""
    if src is None:
        return '缺少 -s/--source_path 参数'
    if not os.path.isdir(src):
        return '数据目录不存在: {}'.format(src)
    if os.path.isdir(os.path.join(src, 'sparse')):
        return None                      # COLMAP 格式
    if os.path.exists(os.path.join(src, 'transforms_train.json')):
        return None                      # Blender/NeRF-Synthetic 格式
    return ('{} 下既没有 sparse/ 也没有 transforms_train.json，'
            '官方 Scene 无法识别场景类型。请确认这是 COLMAP 数据集目录。'
            .format(src))


def patch_scene(cfg):
    """让 Scene 构造完成后自动安装组合 patch。

    比在 train.py 里插一行更稳：官方 training() 内部 gaussians 是局部
    变量，外部拿不到；而 Scene.__init__ 结束时 gaussians 已
    create_from_pcd 完毕、尺度已初始化，正是安装的正确时机。
    """
    from scene import Scene
    orig_init = Scene.__init__

    def new_init(self, args, gaussians, *a, **kw):
        orig_init(self, args, gaussians, *a, **kw)
        patch_combined(cfg)

    Scene.__init__ = new_init


def dump_log(model_path):
    """把致密化日志写进模型目录，供后续分析与论文图表使用。

    split_log 记录了每次致密化时细长高斯的数量与占比，是"方法确实改变
    了致密化行为"的直接证据，论文的效率分析与消融讨论都要用。
    """
    if not (STATE['ad_log'] or STATE['split_log']):
        print('[train_combined] 警告：没有捕获到任何致密化记录。'
              '方法可能未生效，请检查日志里是否有"首次生效"这一行。')
        return
    try:
        os.makedirs(model_path, exist_ok=True)
        out = os.path.join(model_path, 'thin_combined_log.json')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump({'installed': STATE.get('installed', False),
                       'cfg': STATE.get('cfg', {}),
                       'final_iteration': STATE['iteration'],
                       'n_split_events': len(STATE['split_log']),
                       'ad_log': STATE['ad_log'],
                       'split_log': STATE['split_log']},
                      f, indent=2, ensure_ascii=False)
        last = STATE['split_log'][-1]
        # 纯 ASCII 摘要行，便于在 GBK 控制台下也能可靠 grep
        print('[train_combined][DUMP] installed={} n_split_events={} '
              'final_iter={} n_total={} thin_frac={:.6f}'.format(
                  STATE.get('installed', False), len(STATE['split_log']),
                  STATE['iteration'], last.get('n_total', -1),
                  last.get('thin_frac_all', 0.0)))
        print('[train_combined] 致密化日志 -> {}'.format(out))
        print('[train_combined] split 触发 {} 次 | 末次 iter={} '
              '高斯总数={} 其中细长占比 {:.4f}'.format(
                  len(STATE['split_log']), STATE['iteration'],
                  last.get('n_total', -1), last.get('thin_frac_all', 0.0)))
    except Exception as e:
        print('[train_combined] 日志写入失败（不影响训练结果）: {}'.format(e))


def main():
    cfg, remaining = parse_combined_args()

    # 记住调用时的 cwd —— 相对路径必须按它解析，不能按 chdir 之后的 REPO
    orig_cwd = os.getcwd()
    remaining = absolutize_paths(remaining, orig_cwd)

    src = find_value(remaining, ('-s', '--source_path'))
    model_path = find_value(remaining, ('-m', '--model_path'))

    err = check_source(src)
    if err:
        print('[train_combined] 数据检查失败: {}'.format(err))
        print('[train_combined] 调用目录: {}'.format(orig_cwd))
        return 1

    print('[train_combined] 调用目录 = {}'.format(orig_cwd))
    print('[train_combined] 数据源   = {}'.format(src))
    print('[train_combined] 输出目录 = {}'.format(
        model_path or '(官方默认 output/<random>)'))

    # 官方 train.py 依赖相对路径（lpips 权重、SIBR 资源），必须切到仓库目录。
    # 路径已在上面绝对化，chdir 之后不会再受影响。
    os.chdir(REPO)

    if cfg['ours_thin']:
        print('[train_combined] 模式 = ours（细长结构感知自适应致密化）')
        patch_scene(cfg)
    else:
        print('[train_combined] 模式 = base（官方原版，未安装任何 patch）')

    sys.argv = ['train.py'] + remaining

    import runpy
    try:
        runpy.run_path(os.path.join(REPO, 'train.py'), run_name='__main__')
    finally:
        # 即使训练中途报错也尽量把已有日志落盘，便于诊断
        if cfg['ours_thin'] and model_path:
            dump_log(model_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
