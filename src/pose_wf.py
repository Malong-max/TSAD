"""按位姿可信度对光度损失做频率选择性加权。

## 依据的三条实测事实（都在 docs/STEP3_方向A前提确认.md 里）

1. 联合优化后残余位姿误差 0.1164°，值 3.7 dB，且已确认无便宜办法再降
2. 损失集中在细结构：按 GT 梯度四分档，PSNR 差 1.231/2.048/3.318/4.271，比值 3.47
3. 1.8% 的相机整个 se(3) 发散（`000247.jpg` 校正率 −19.2%）

## 思路

位姿不准的相机，其**高频**梯度会把高斯拉向错误的世界坐标位置；低频分量对
这点误差不敏感。所以按相机的位姿可信度决定"信它的高频到什么程度"：

    L_i = L1(low(I), low(gt)) + a_i * L1(high(I), high(gt))
    a_i = exp(-lam * u_norm_i)

u_i 用位姿增量的抖动量估：收敛的相机 |dw| 趋于零，发散的持续漂移。**不需要
GT 位姿**，所以这个量在真实场景里也能算 —— 不像多视几何一致性那样，在人工
加噪 benchmark 上是作弊。顺带把那 1.8% 的发散相机自动软排除。

## 为什么不是"抑制高斯膨胀"

gauss_stats.py 实测：E3 与 base 的高斯尺度分布几乎相同（几何平均 −1.88%，
高斯数 −2.8%，各向异性 −4.0%）。形状没变，是位置错了，所以没有"被吞掉的
细节"可释放。同理 probe_frozen.py 已证明限制高斯自由度方向为负。
"""
import torch
import torch.nn.functional as F


def gauss_kernel1d(sigma, device):
    """一维高斯核。半径取 3 sigma，够覆盖 99.7%，再大只是徒增开销。"""
    r = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def lowpass(img, k1d):
    """可分离高斯低通。img 是 (C,H,W)。

    分成两次一维卷积而不是一次二维：二维核在 sigma=2 时是 13x13=169 次乘加，
    分离后是 26 次，逐迭代都要跑，差别不可忽略。
    reflect 填充避免边界被压暗而产生假的高频残差。
    """
    c = img.shape[0]
    r = (k1d.numel() - 1) // 2
    x = img.unsqueeze(0)
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(x, (r, r, 0, 0), mode='reflect')
    x = F.conv2d(x, kx, groups=c)
    x = F.pad(x, (0, 0, r, r), mode='reflect')
    x = F.conv2d(x, ky, groups=c)
    return x.squeeze(0)


class PoseTrust:
    """逐相机位姿可信度，由位姿增量的抖动量估计。

    u_i = EMA(|w_i(t) - w_i(t-1)|)，只用旋转部分：平移残余与旋转残余的相关性
    实测 0.946，两者同向，加进来不增信息还要处理量纲（平移是世界单位、旋转是
    弧度，配比只能靠拍）。

    归一化用当前 batch 的中位数而不是最大值：最大值由那 1.8% 的发散相机决定，
    会把正常相机全挤到 u_norm~0，权重失去区分度。
    """

    def __init__(self, n, beta=0.99, lam=3.0, device='cuda'):
        self.jitter = torch.zeros(n, device=device)
        self.prev = None
        self.beta = beta
        self.lam = lam
        self.warm = 0

    @torch.no_grad()
    def update(self, w):
        """w 是 CameraPoseDelta.w，形状 (n,3)。每次位姿 step 后调一次。"""
        cur = w.detach()
        if self.prev is not None:
            d = (cur - self.prev).norm(dim=-1)
            self.jitter.mul_(self.beta).add_(d, alpha=1.0 - self.beta)
            self.warm += 1
        self.prev = cur.clone()

    @torch.no_grad()
    def alpha(self, idx):
        """第 idx 个相机的高频权重，范围 (0,1]。冷启动期返回 1。"""
        if self.warm < 50:
            return 1.0
        med = self.jitter.median().clamp_min(1e-12)
        u = (self.jitter[idx] / med - 1.0).clamp_min(0.0)
        return float(torch.exp(-self.lam * u))

    @torch.no_grad()
    def stats(self):
        if self.warm < 50:
            return dict(warm=self.warm)
        j = self.jitter
        med = j.median().clamp_min(1e-12)
        u = (j / med - 1.0).clamp_min(0.0)
        a = torch.exp(-self.lam * u)
        return dict(warm=self.warm, jitter_med=float(med),
                    alpha_mean=float(a.mean()), alpha_min=float(a.min()),
                    n_suppressed=int((a < 0.5).sum()))


def patch_loss(cfg, STATE):
    """把 train.py:120 的 l1_loss 换成频率加权版。

    拦 l1_loss 而不是改 train.py：它在 train.py 里是模块级 `from ... import`，
    在 runpy 执行 train.py **之前**替换 utils.loss_utils.l1_loss 即可被拿到。
    相机身份由 render_shim 记在 STATE['cur_idx'] —— 渲染紧接着算损失，中间没有
    别的相机插入，所以这个对应是可靠的；l1_loss 本身拿不到相机。

    training_report 里也调 l1_loss（测试集评估），那里 cur_idx 是 None，
    自动退回原始实现，不会污染指标。
    """
    import utils.loss_utils as LU
    orig = LU.l1_loss
    dev = 'cuda'
    k1d = gauss_kernel1d(cfg.wf_sigma, dev)
    STATE['trust'] = PoseTrust(STATE['n_cams'], beta=cfg.wf_beta,
                               lam=cfg.wf_lam, device=dev)
    STATE['wf_log'] = []

    def l1_patched(net, gt):
        idx = STATE.get('cur_idx')
        it = STATE['iteration']
        if idx is None or it < cfg.wf_start or net.dim() != 3:
            return orig(net, gt)
        loss, a = split_loss(net, gt, STATE['trust'], idx, k1d, orig)
        if it % 2000 == 0 and len(STATE['wf_log']) < 40:
            STATE['wf_log'].append(dict(iter=it, alpha=a,
                                        **STATE['trust'].stats()))
        return loss

    LU.l1_loss = l1_patched
    print('[pose_wf] 频率加权已启用：sigma={} lam={} 从第 {} 步生效'.format(
        cfg.wf_sigma, cfg.wf_lam, cfg.wf_start))


def split_loss(img, gt, trust, idx, k1d, l1):
    """频率分离的 L1。低频权重恒为 1，高频权重按位姿可信度衰减。

    只加权高频、低频不动，是为了保证即使 alpha 全压到 0，损失也仍然是一个
    合理的目标（模糊图对齐），不会出现某个相机完全不提供梯度的退化情况。
    """
    a = trust.alpha(idx) if trust is not None else 1.0
    if a >= 0.999:
        return l1(img, gt), a
    lo_i = lowpass(img, k1d)
    lo_g = lowpass(gt, k1d)
    return l1(lo_i, lo_g) + a * l1(img - lo_i, gt - lo_g), a
