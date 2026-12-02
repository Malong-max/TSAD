"""可微位姿优化：每个训练相机学一个 se(3) 增量，修正带噪位姿。

## 为什么不能直接把 world_view_transform 变成 nn.Parameter

diff_gaussian_rasterization 的 backward 返回的梯度元组里，
第 9 位（raster_settings）是 None —— viewmatrix 就在 raster_settings 里。
**梯度到不了 viewmatrix。** 直接把它设成可训练参数的话，梯度恒为零，
训练看起来在跑但位姿一动不动，还会得出"联合优化没用"的假结论。

## 等价变换：把增量作用到高斯上，而不是相机上

渲染只依赖相机与场景的**相对**位姿。把相机左乘一个增量，等价于
把所有高斯反向变换一次：

  相机侧：  x_cam = (dT @ W2C) @ x_world
  高斯侧：  x_cam = W2C @ (dT_world @ x_world)，其中 dT_world = C2W @ dT @ W2C

后者只碰 means3D 和 rotations，这两个梯度光栅化器都返回（grad_means3D /
grad_rotations），所以梯度能正常回传。

实现上取更简洁的等价形式：直接在相机坐标系里做增量。
  x_cam' = dR @ (W2C @ x_world) + dt
即先按原位姿变到相机系，再在相机系里施加增量。这与"相机左乘 dT^{-1}"等价，
而且 dR/dt 的物理含义就是相机自身的朝向/位置修正量，和 pose_noise.py
注入噪声时用的坐标约定完全一致，两边可以直接对消。

## 参数化

每相机 6 个自由度，轴角 w(3) + 平移 t(3)，初值全零（即不改动）。
零初值下 exp(w) = I，所以训练一开始的行为与不加优化完全相同，
不会在第 0 步就扰动已经很脆弱的带噪重建。
"""
import torch
import torch.nn as nn


def so3_exp(w):
    """轴角 -> 旋转矩阵，支持 batch。w: (...,3) -> (...,3,3)

    小角度用泰勒展开避免 theta->0 时除零；这里必须可微，
    所以不能像 pose_noise.rodrigues 那样用 numpy 分支。
    """
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / theta
    K = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    K[..., 0, 1] = -k[..., 2]
    K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2]
    K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]
    K[..., 2, 1] = k[..., 0]
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    s = torch.sin(theta).unsqueeze(-1)
    c = (1.0 - torch.cos(theta)).unsqueeze(-1)
    return eye + s * K + c * (K @ K)


def quat_mul(a, b):
    """四元数乘法，(w,x,y,z) 顺序 —— 与 utils.general_utils.build_rotation 一致。
    a: (...,4), b: (N,4) 或 (...,4)"""
    aw, ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3], a[..., 3:4]
    bw, bx, by, bz = b[..., 0:1], b[..., 1:2], b[..., 2:3], b[..., 3:4]
    return torch.cat([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def rotmat_to_quat(R):
    """(3,3) -> (4,) 四元数 (w,x,y,z)。用 trace 主分支，w 不会接近 0，
    因为这里的 R 是小角度增量（初值恒等），trace 接近 3。"""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    w = torch.sqrt((1.0 + t).clamp_min(1e-12)) * 0.5
    d = (4.0 * w).clamp_min(1e-8)
    return torch.stack([
        w,
        (R[2, 1] - R[1, 2]) / d,
        (R[0, 2] - R[2, 0]) / d,
        (R[1, 0] - R[0, 1]) / d,
    ])


class CameraPoseDelta(nn.Module):
    """全部训练相机的 se(3) 增量。按 uid 索引，测试相机不在其中。"""

    def __init__(self, uids, names=None):
        super().__init__()
        self.uid2idx = {int(u): i for i, u in enumerate(uids)}
        n = len(self.uid2idx)
        # uid 只在本次进程内有意义（是 shuffle 后的枚举序号），要和注入侧
        # 的真值噪声对齐必须靠 image_name，所以这里一并记下来。
        self.idx2name = (list(names) if names is not None
                         else [None] * n)
        # 零初值：训练第 0 步的行为与不加优化完全一致
        self.w = nn.Parameter(torch.zeros(n, 3))
        self.t = nn.Parameter(torch.zeros(n, 3))

    def has(self, uid):
        return int(uid) in self.uid2idx

    def get(self, uid):
        """返回 (dR (3,3), dt (3,))，都在相机坐标系下"""
        i = self.uid2idx[int(uid)]
        return so3_exp(self.w[i]), self.t[i]

    def apply_to_gaussians(self, uid, xyz, quat, viewmatrix):
        """把相机系增量等价地作用到高斯的世界坐标上。

        目标：x_cam' = dR @ (W2C @ x_w) + dt
        改写成只动世界坐标的形式 x_w' = A @ x_w + b，使
        W2C @ x_w' == dR @ (W2C @ x_w) + dt：
            W2C = [R|T]（齐次），设 x_w' = A x_w + b
            R A x_w + R b + T = dR (R x_w + T) + dt
        取 A = R^{-1} dR R = R^T dR R，则左边旋转项 = dR R x_w ✓
        再解 b：R b + T = dR T + dt  =>  b = R^T (dR T + dt - T)

        协方差的旋转部分同样左乘 A（尺度不变，因为 A 是旋转矩阵）。

        viewmatrix 是 3DGS 存的 **转置** 形式（cameras.py 里 .transpose(0,1)），
        所以 R_w2c = viewmatrix[:3,:3].T，T = viewmatrix[3,:3]。
        """
        dR, dt = self.get(uid)
        R = viewmatrix[:3, :3].transpose(0, 1)      # R_w2c
        T = viewmatrix[3, :3]                        # t_w2c
        A = R.transpose(0, 1) @ dR @ R
        b = R.transpose(0, 1) @ (dR @ T + dt - T)
        xyz_new = xyz @ A.transpose(0, 1) + b
        q_delta = rotmat_to_quat(A)
        quat_new = quat_mul(q_delta.unsqueeze(0), quat)
        return xyz_new, quat_new

    @torch.no_grad()
    def magnitude(self):
        """当前学到的增量量级，用来核对是不是真的在动"""
        deg = torch.rad2deg(self.w.norm(dim=-1))
        tn = self.t.norm(dim=-1)
        return dict(rot_deg_mean=float(deg.mean()),
                    rot_deg_max=float(deg.max()),
                    trans_mean=float(tn.mean()),
                    trans_max=float(tn.max()))

    @torch.no_grad()
    def dump_per_cam(self):
        """逐相机的 w/t，键为 image_name，供离线算残余位姿误差。"""
        w = self.w.detach().cpu().numpy()
        t = self.t.detach().cpu().numpy()
        out = {}
        for uid, i in self.uid2idx.items():
            key = self.idx2name[i]
            if key is None:          # 没传 names 时退回 uid，只能同进程内用
                key = 'uid_{}'.format(uid)
            out[key] = dict(w=w[i].tolist(), t=t[i].tolist())
        return out
