"""方法训练入口：官方 train.py 的薄包装，不修改官方文件。

与 train_thin.py 同一设计：base 组走完全未经修改的官方路径，
ours 组只打补丁，两组共用同一份仓库与同一条命令行。

三个关键实现决定（都有理由，别随手改）：

1 **对齐损失独立 backward，不并进官方 loss。**
  align_loss 只依赖 get_xyz / get_scaling / get_rotation 与相机常量，
  计算图**完全不经过光栅器**，故可单独 backward，梯度累加到同一批参数上。
  好处是不触碰 viewspace_point_tensor.grad —— 官方致密化的判据正是它，
  并进官方 loss 会连带改变致密化行为，那样消融就分不清是对齐起的作用
  还是致密化被动变了。踩过的坑见 [[3dgs-pose-robustness-project]] 里
  adaptive_density 那次：改了致密化又同时改了监督，归因做不了。

2 **补丁挂在 update_learning_rate 上取 iteration。**
  官方 training() 里 iteration 是局部变量，render 的签名里也没有它。
  而 update_learning_rate(iteration) 每个 iter 恰好被调用一次且带着它。

3 **align_from 默认 3000。** 致密化从 500 开始、opacity 在 3000 重置，
  更早加约束等于在高斯数量与位置都没稳下来时就固定朝向。

用法（base 组）：
  python train_align.py -s ../data/selfcap/hallE_am -m ../output/sc_hallE_R0 \
      --eval -r 1 --iterations 30000

用法（ours 组）：
  python train_align.py -s ... -m ../output/sc_hallE_A1 --eval -r 1 \
      --iterations 30000 --align --lambda_align 0.05

M5 三组对照：
  --align --align_mode rand   阴性：随机切向
  --align --align_mode grad   朴素：图像梯度正交方向
  --align --align_mode ridge  本文方法（默认）
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

STATE = dict(it=0, cache=None, cfg=None, n_hit=0, loss_sum=0.0, n_call=0)


def parse_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--align', action='store_true', help='启用细长几何对齐')
    ap.add_argument('--lambda_align', type=float, default=0.05)
    ap.add_argument('--align_mode', default='ridge',
                    choices=['ridge', 'rand', 'grad'])
    ap.add_argument('--align_from', type=int, default=3000)
    ap.add_argument('--align_until', type=int, default=30000)
    ap.add_argument('--align_every', type=int, default=1,
                    help='每 N 个 iter 加一次（>1 用于省时间的粗扫）')
    ap.add_argument('--k_sigma', type=float, default=2.1976,
                    help='脊检测的尺度->像素宽标定常数，须与评测端一致')
    ap.add_argument('--align_cache', default=None,
                    help='脊缓存目录，默认 <model_path>/../_align_cache/<场景名>')
    ap.add_argument('--sparse_n', type=int, default=0,
                    help='只用 N 个训练视角（均匀抽帧）。测试视角不变，'
                         '故与密集基线的指标完全可比。0 = 用全部')
    ap.add_argument('--rdensify', action='store_true',
                    help='脊区自适应致密化（对齐失败后的新方向，可单独使用）')
    ap.add_argument('--rdens_scale', type=float, default=0.5,
                    help='脊区致密化阈值倍数，<1 只降不升；1.0 精确退化为官方')
    ap.add_argument('--rdens_views', type=int, default=8,
                    help='每轮致密化采样几个视角求脊命中并集')
    ap.add_argument('--align_include_test', action='store_true',
                    help='M5 阳性对照 R_oracle：把测试视角的脊也用上'
                         '（--align 时加进对齐损失，--rdensify 时参与'
                         '致密化决策），均只用脊、不用其光度损失。'
                         '这是**故意泄漏**，只用来量回收上界，绝不可用于主表。')
    known, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def _cache_dir(cfg, source_path):
    if cfg.align_cache:
        return cfg.align_cache
    name = os.path.basename(os.path.normpath(source_path))
    return os.path.join(os.path.dirname(HERE), 'output',
                        '_align_cache', name)


def _sparsify(scene, n):
    """把训练相机均匀抽成 n 个。测试相机一律不动。

    两个坑：
    1 Scene.__init__ 里 `if shuffle: random.shuffle(...)`，所以
      self.train_cameras 的顺序是**打乱的**。直接按下标等间隔取等于随机取，
      得不到空间上均匀的子集。故必须先按 image_name 排序（视频帧名就是
      拍摄顺序）再 linspace。
    2 train_cameras 是 {resolution_scale: [cam]} 的字典，每个 scale 都要过滤，
      否则不同 scale 下的子集不一致。
    """
    import numpy as np
    picked = None
    for scale in list(scene.train_cameras.keys()):
        cams = scene.train_cameras[scale]
        if not cams or n >= len(cams):
            continue
        order = sorted(range(len(cams)), key=lambda i: cams[i].image_name)
        idx = np.linspace(0, len(order) - 1, n).round().astype(int)
        idx = sorted(set(order[i] for i in idx))
        scene.train_cameras[scale] = [cams[i] for i in idx]
        if picked is None:
            picked = [cams[i].image_name for i in idx]
    print('[sparse] 训练视角 -> %d 个: %s' % (len(picked or []),
                                            ','.join(picked or [])),
          flush=True)


def install(cfg):
    """装三个补丁：Scene 建完后建缓存、LR 更新时记 iteration、render 时加损失。"""
    import torch
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    import gaussian_renderer
    import thin_align as TA

    orig_scene = Scene.__init__
    orig_lr = GaussianModel.update_learning_rate
    orig_render = gaussian_renderer.render

    def new_scene(self, args, gaussians, *a, **kw):
        orig_scene(self, args, gaussians, *a, **kw)
        if cfg.sparse_n:
            _sparsify(self, cfg.sparse_n)
        STATE['gaussians'] = gaussians
        if not (cfg.align or cfg.rdensify):
            return                 # 纯稀疏基线：不建脊缓存，省一两分钟
        cams = list(self.getTrainCameras())
        n_tr = len(cams)
        if cfg.align_include_test:
            cams += list(self.getTestCameras())
            print('[align] !! R_oracle 模式：测试视角的脊也进损失，'
                  '结果只能用于上界，不得进主表 !!', flush=True)
        cd = _cache_dir(cfg, args.source_path)
        print('[align] 建脊缓存 %d 个视角（训练 %d）-> %s'
              % (len(cams), n_tr, cd), flush=True)
        STATE['cache'] = TA.build_cache(cams, cfg.k_sigma, cd)
        if cfg.rdensify:
            import thin_densify as TD
            # R_oracle 下连测试视角的脊也参与致密化决策 = 致密化版的上界
            TD.install(gaussians, cams, STATE['cache'],
                       scale=cfg.rdens_scale, views=cfg.rdens_views)
        # 训练循环只会 render 训练视角，故 R_oracle 还需在训练步里
        # 主动对测试视角补一次对齐损失，见 new_render 的 oracle 分支。
        STATE['test_cams'] = (list(self.getTestCameras())
                              if cfg.align_include_test else [])

    def new_lr(self, iteration):
        STATE['it'] = iteration
        return orig_lr(self, iteration)

    def new_render(viewpoint_camera, pc, *a, **kw):
        out = orig_render(viewpoint_camera, pc, *a, **kw)
        it = STATE['it']
        if (cfg.align and STATE['cache'] is not None
                and torch.is_grad_enabled()
                and cfg.align_from <= it <= cfg.align_until
                and it % cfg.align_every == 0
                and viewpoint_camera.image_name in STATE['cache']):
            loss, n = TA.align_loss(pc, viewpoint_camera, STATE['cache'],
                                    mode=cfg.align_mode)
            if n > 0:
                (cfg.lambda_align * loss).backward()
                STATE['loss_sum'] += float(loss)
                STATE['n_hit'] += n
                STATE['n_call'] += 1
            # R_oracle：每步再随机抽一个测试视角补一次对齐损失。
            # 只加对齐项，不碰它的 GT 像素，所以泄漏的是"测试视角上细长
            # 结构的朝向"，正是要量的那个上界。
            tc = STATE.get('test_cams') or []
            if tc:
                import random
                cam_t = tc[random.randrange(len(tc))]
                if cam_t.image_name in STATE['cache']:
                    lt, nt = TA.align_loss(pc, cam_t, STATE['cache'],
                                           mode=cfg.align_mode)
                    if nt > 0:
                        (cfg.lambda_align * lt).backward()
            if it % 1000 == 0 and STATE['n_call'] > 0:
                print('[align] it=%d mode=%s L=%.5f hit=%d/%d calls=%d'
                      % (it, cfg.align_mode,
                         STATE['loss_sum'] / STATE['n_call'],
                         STATE['n_hit'] // STATE['n_call'],
                         pc.get_xyz.shape[0], STATE['n_call']), flush=True)
                STATE['loss_sum'], STATE['n_hit'], STATE['n_call'] = 0.0, 0, 0
        return out

    Scene.__init__ = new_scene
    GaussianModel.update_learning_rate = new_lr
    gaussian_renderer.render = new_render
    # train.py 里写的是 `from gaussian_renderer import render`，但它由
    # runpy 在 install() **之后**才执行，那次 from-import 取到的已经是
    # new_render，所以替换模块属性就够了，不必再去改 train 模块的全局名。
    return orig_render


def _abs_path_args():
    """把 -s / -m 的值转成绝对路径，必须在 os.chdir(REPO) **之前**调用。

    官方 train.py 不 chdir，我们为了 SIBR / lpips 的相对依赖 chdir 到 REPO，
    于是用户给的相对路径基准被悄悄换掉：在 D:\\happy\\3DGS 下传
    `data/selfcap/hallE_am` 会被解析成 `gaussian-splatting/data/selfcap/...`。
    报错形式是 FileNotFoundError 或 COLMAP 读不到 sparse，很难一眼看出根因。
    """
    keys = ('-s', '--source_path', '-m', '--model_path', '-i', '--images')
    for i, a in enumerate(sys.argv[:-1]):
        if a in keys:
            sys.argv[i + 1] = os.path.abspath(sys.argv[i + 1])


def main():
    cfg = parse_args()
    _abs_path_args()
    os.chdir(REPO)
    if cfg.align or cfg.rdensify or cfg.sparse_n:
        install(cfg)
        bits = []
        if cfg.sparse_n:
            bits.append('sparse(n=%d)' % cfg.sparse_n)
        if cfg.align:
            bits.append('align(mode=%s lambda=%g from=%d)'
                        % (cfg.align_mode, cfg.lambda_align, cfg.align_from))
        if cfg.rdensify:
            bits.append('rdensify(scale=%g views=%d)'
                        % (cfg.rdens_scale, cfg.rdens_views))
        print('[train_align] 模式 = ours  ' + ' + '.join(bits))
    else:
        print('[train_align] 模式 = base（官方原版，无任何改动）')
    import runpy
    runpy.run_path(os.path.join(REPO, 'train.py'), run_name='__main__')


if __name__ == '__main__':
    main()
