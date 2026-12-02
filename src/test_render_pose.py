"""render_pose 自检：零增量时必须与官方 render 逐像素一致。

这一条不通过，base 与 ours 就不可比 —— 差距里会混进"我这层包装本身
改变了渲染"这一项。需要 CUDA 和一个已训练好的模型。

用法：
  python src/test_render_pose.py -m output/pose_s0_r0 -s data/tandt/truck
"""
import os
import sys
import argparse
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', '--model', required=True)
    ap.add_argument('-s', '--source', required=True)
    ap.add_argument('-r', '--resolution', type=int, default=1)
    a = ap.parse_args()
    # chdir 之前先定住绝对路径，否则相对路径会失效
    a.model = os.path.abspath(a.model)
    a.source = os.path.abspath(a.source)
    os.chdir(REPO)

    from scene import Scene, GaussianModel
    from gaussian_renderer import render as official_render
    from arguments import ModelParams, PipelineParams
    import render_pose as rp
    import pose_opt as po

    parser = argparse.ArgumentParser()
    # 不能用 sentinel=True：那会把默认值全变成 None 哨兵（供 cfg_args 覆盖用），
    # 这里是独立自检、不读 cfg_args，需要真实默认值
    mp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([])
    args.model_path = os.path.abspath(a.model)
    args.source_path = os.path.abspath(a.source)
    args.resolution = a.resolution
    args.eval = True
    args.images = 'images'
    args.depths = ''      # truck 没有 depth_params.json，不给空串会报错
    dataset = mp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device='cuda')

    cams = scene.getTrainCameras()[:3]
    uids = [c.uid for c in cams]
    delta = po.CameraPoseDelta(uids).cuda()   # 全零

    worst = 0.0
    for c in cams:
        with torch.no_grad():
            r0 = official_render(c, gaussians, pipe, bg)['render']
            r1 = rp.render_with_delta(c, gaussians, pipe, bg, delta)['render']
            r2 = rp.render_with_delta(c, gaussians, pipe, bg, None)['render']
        e1 = (r0 - r1).abs().max().item()
        e2 = (r0 - r2).abs().max().item()
        worst = max(worst, e1, e2)
        print('  uid={:3d} 零增量差异={:.3e}  delta=None差异={:.3e}'
              .format(c.uid, e1, e2))

    print('\n[1] 零增量 == 官方 render      最大差异 {:.3e}'.format(worst))
    assert worst < 2e-3, worst

    # force_precomp 让无增量的相机也走 Python SH，
    # 这样对照组与实验组渲染路径一致，差异只来自位姿本身
    worst_fp = 0.0
    for c in cams:
        with torch.no_grad():
            ra = rp.render_with_delta(c, gaussians, pipe, bg, delta,
                                      force_precomp=True)['render']
            rb = rp.render_with_delta(c, gaussians, pipe, bg, None,
                                      force_precomp=True)['render']
        worst_fp = max(worst_fp, (ra - rb).abs().max().item())
    # 这里剩下的差异是零增量下 apply_to_gaussians 对 xyz 的浮点扰动，
    # 经 SH 方向归一化放大后的结果（约 7e-4，8bit 下 0.18 灰阶），
    # 不是路径差异 —— 路径一致由 force_precomp 结构性保证。
    print('[1b] force_precomp 浮点复现    最大差异 {:.3e}'.format(worst_fp))
    assert worst_fp < 2e-3, worst_fp

    # 非零增量必须真的改变图像，否则等于没接上
    with torch.no_grad():
        delta.w[0] = torch.tensor([0.01, 0.0, 0.0], device='cuda')
    with torch.no_grad():
        rd = rp.render_with_delta(cams[0], gaussians, pipe, bg, delta)['render']
        r0 = official_render(cams[0], gaussians, pipe, bg)['render']
    d = (r0 - rd).abs().mean().item()
    print('[2] 0.57度增量改变图像         平均差异 {:.5f}'.format(d))
    assert d > 1e-4, d

    # 梯度必须从图像回到位姿参数
    delta.zero_grad()
    out = rp.render_with_delta(cams[0], gaussians, pipe, bg, delta)
    out['render'].mean().backward()
    gw = delta.w.grad[0].abs().max().item()
    gt = delta.t.grad[0].abs().max().item()
    print('[3] 梯度回到位姿参数           |dw|={:.3e} |dt|={:.3e}'
          .format(gw, gt))
    assert gw > 0 and gt > 0, (gw, gt)
    print('\n全部通过，可以接进训练。')


if __name__ == '__main__':
    main()
