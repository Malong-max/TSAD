# -*- coding: utf-8 -*-
"""带 effective-rank 正则的 3DGS 训练，用于 docs/rank_premise.md 的前提验证。

做法：import 官方 train.py 的 training()，用 monkey-patch 往 loss 里加正则项，
**不改官方文件**（项目惯例）。补丁打在 l1_loss 上 —— 它在 loss 表达式里
第一个被调用，把正则项加在它的返回值上等价于加在总 loss 上，且不必复制
整个 training 循环（复制会引入与官方实现漂移的风险）。

用法：
  python src/train_rank.py -s data/tandt/truck -m output/rank_l01 \
      --rank_lambda 0.01 --iterations 30000 -r 2
  --rank_lambda 0 就是原始 3DGS，用同一条代码路径跑对照组，
  保证 R0 与 R1 的唯一差别是正则项（这点很重要，否则差异可能来自实现细节）。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'gaussian-splatting'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from rank_reg import rank_loss

_STATE = {'lam': 0.0, 'target': 3.0, 'gaussians': None, 'n': 0, 'acc': 0.0}


def patch():
    """把正则项挂到 utils.loss_utils.l1_loss 上。

    官方 train.py 里 `Ll1 = l1_loss(image, gt_image)` 每次迭代恰好调用一次，
    随后 loss = (1-λd)*Ll1 + λd*(1-ssim)。在 Ll1 上加 reg 会被 (1-λd) 缩放，
    λd 默认 0.2，故实际权重是 0.8*rank_lambda —— 这里预先除掉，
    使 --rank_lambda 就是加在总 loss 上的真实权重，便于和论文量级对齐。
    """
    import utils.loss_utils as L
    import train as T
    orig = L.l1_loss

    def wrapped(a, b):
        base = orig(a, b)
        g = _STATE['gaussians']
        if _STATE['lam'] <= 0 or g is None:
            return base
        r = rank_loss(g.get_scaling, _STATE['target'])
        _STATE['n'] += 1
        _STATE['acc'] += float(r)
        return base + (_STATE['lam'] / 0.8) * r

    L.l1_loss = wrapped
    T.l1_loss = wrapped          # train.py 是 from ... import l1_loss

    # gaussians 是 training() 的局部变量，外部拿不到；拦构造函数记下实例。
    # training() 里只 new 一次 GaussianModel，所以这里拿到的就是那一个。
    import scene.gaussian_model as GM
    gorig = GM.GaussianModel.__init__

    def ginit(self, *a, **k):
        gorig(self, *a, **k)
        _STATE['gaussians'] = self

    GM.GaussianModel.__init__ = ginit
    T.GaussianModel.__init__ = ginit
    return orig


def main():
    import train as T
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from argparse import ArgumentParser

    ap = ArgumentParser()
    lp, op, pp = ModelParams(ap), OptimizationParams(ap), PipelineParams(ap)
    ap.add_argument('--rank_lambda', type=float, default=0.0)
    ap.add_argument('--rank_target', type=float, default=3.0)
    ap.add_argument('--ip', type=str, default='127.0.0.1')
    ap.add_argument('--port', type=int, default=6009)
    ap.add_argument('--debug_from', type=int, default=-1)
    ap.add_argument('--detect_anomaly', action='store_true', default=False)
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--disable_viewer', action='store_true', default=True)
    ap.add_argument('--test_iterations', nargs='+', type=int,
                    default=[7000, 30000])
    ap.add_argument('--save_iterations', nargs='+', type=int,
                    default=[7000, 30000])
    ap.add_argument('--checkpoint_iterations', nargs='+', type=int, default=[])
    ap.add_argument('--start_checkpoint', type=str, default=None)
    a = ap.parse_args(sys.argv[1:])

    _STATE['lam'] = a.rank_lambda
    _STATE['target'] = a.rank_target
    patch()
    print('[train_rank] rank_lambda={} target={}  (0 表示纯原版 3DGS)'
          .format(a.rank_lambda, a.rank_target), flush=True)

    torch.autograd.set_detect_anomaly(a.detect_anomaly)
    T.training(lp.extract(a), op.extract(a), pp.extract(a),
               a.test_iterations, a.save_iterations,
               a.checkpoint_iterations, a.start_checkpoint, a.debug_from)
    if _STATE['n']:
        print('[train_rank] 正则项均值 = {:.4f}（{} 次迭代）'
              .format(_STATE['acc'] / _STATE['n'], _STATE['n']))


if __name__ == '__main__':
    main()
