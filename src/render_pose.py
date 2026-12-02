"""带位姿增量的渲染包装：几何等价之外，把球谐的视角相关性也做对。

## 为什么需要这一层

pose_opt.apply_to_gaussians 保证了**几何**等价（投影位置、协方差都对），
但球谐颜色是视角相关的，而 SH 系数固定在世界系、不随高斯一起转：

  真值（相机动）： dir = x_w - c'，    SH 系数不变
  朴素（高斯动）： dir = (A x_w + b) - c，SH 系数不变 -> 方向差了一个 A

1-2 度的增量下这个偏差很小，但它会给位姿梯度引入系统性偏差。
前两个方向就是被"小的系统性偏差"坑掉的，这里不留这种账。

## 精确解法

不走光栅化器内部的 SH，改用 colors_precomp 通道（grad_colors_precomp 存在，
梯度照样回传）：在 Python 里用**真实的新相机中心 c'** 和**原始高斯位置**
算视角方向，SH 求值就完全正确，不需要旋转 SH 系数。

c' 可以从 dR/dt 可微地算出来（见 new_cam_center），所以颜色这条路径上的
梯度也能回到位姿参数，不是只有几何那条路。

代价：Python 端 SH 求值比 CUDA 内部慢。`exact_sh=False` 可切回朴素版，
用来量化这项偏差到底值不值这个开销 —— 这是个能写进论文的消融。
"""
import math
import torch
from diff_gaussian_rasterization import (GaussianRasterizationSettings,
                                         GaussianRasterizer)
from utils.sh_utils import eval_sh


def new_cam_center(dR, dt, viewmatrix):
    """增量作用后的相机中心（世界系），可微。

    原位姿 x_cam = R x_w + T，增量后 x_cam = dR(R x_w + T) + dt
    即新的 W2C 为 R' = dR R, T' = dR T + dt
    相机中心 c' = -R'^T T' = -(dR R)^T (dR T + dt)
    """
    R = viewmatrix[:3, :3].transpose(0, 1)
    T = viewmatrix[3, :3]
    Rn = dR @ R
    Tn = dR @ T + dt
    return -(Rn.transpose(0, 1) @ Tn)


def render_with_delta(viewpoint_camera, pc, pipe, bg_color, delta,
                      scaling_modifier=1.0, exact_sh=True,
                      use_trained_exp=False, force_precomp=False,
                      floor=None):
    """官方 render 的等价版本，额外施加 delta 给出的位姿增量。

    delta 为 None 或该相机不在 delta 中时，行为与官方 render 完全一致。
    """
    vm = viewpoint_camera.world_view_transform
    use = delta is not None and delta.has(viewpoint_camera.uid)

    means3D = pc.get_xyz
    rotations = pc.get_rotation
    campos = viewpoint_camera.camera_center
    if use:
        dR, dt = delta.get(viewpoint_camera.uid)
        means3D, rotations = delta.apply_to_gaussians(
            viewpoint_camera.uid, means3D, rotations, vm)
        if exact_sh:
            # 用真实新相机中心 + 原始高斯位置算方向，SH 才是对的
            campos = new_cam_center(dR, dt, vm)

    screenspace_points = torch.zeros_like(
        pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device='cuda')
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=math.tan(viewpoint_camera.FoVx * 0.5),
        tanfovy=math.tan(viewpoint_camera.FoVy * 0.5),
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=vm,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # force_precomp：即使本相机没有增量，也走 Python 端 SH。
    # 用途是让对照组与实验组走**同一条渲染路径** —— Python SH 与 CUDA 内部
    # SH 有约 7e-4 的浮点差异（8bit 下约 0.18 灰阶），本身无害，
    # 但若只有实验组走这条路，两组就多了一个恒定差异项。
    shs = None
    colors_precomp = None
    if (use and exact_sh) or force_precomp:
        # Python 端求 SH：方向用新相机中心和**原始**高斯位置
        # （原始位置 + 新中心 == 新位置 + 原中心，二者等价，这里取前者
        #  因为 SH 系数是定义在原始世界系下的）
        feats = pc.get_features
        shs_view = feats.transpose(1, 2).view(
            -1, 3, (pc.max_sh_degree + 1) ** 2)
        dir_pp = pc.get_xyz - campos.repeat(feats.shape[0], 1)
        dir_pp = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    else:
        shs = pc.get_features

    # 机制 A：位姿误差感知的尺度下限。floor=(eps_rot, eps_t, tau)。
    # 放在这里而不是改 GaussianModel.get_scaling：下限依赖**当前相机**的深度，
    # 是逐相机量，不能挂在模型上。
    scales = pc.get_scaling
    if floor is not None:
        import pose_aware as pa
        scales = pa.apply_floor(scales, means3D, vm, *floor)

    rendered_image, radii, depth_image = rasterizer(
        means3D=means3D,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=pc.get_opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None)

    # 曝光补偿：官方 train.py 默认开启（--train_test_exp 之外的独立机制），
    # 缺了它 base 与 ours 不可比
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = (torch.matmul(
            rendered_image.permute(1, 2, 0), exposure[:3, :3]
        ).permute(2, 0, 1) + exposure[:3, 3, None, None])

    return {
        'render': rendered_image.clamp(0, 1),
        'viewspace_points': screenspace_points,
        'visibility_filter': (radii > 0).nonzero(),
        'radii': radii,
        'depth': depth_image,
    }
