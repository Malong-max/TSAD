# -*- coding: utf-8 -*-
"""effective rank 正则化的最小实现，用于前提验证（见 docs/rank_premise.md）。

Effective Rank（arXiv:2406.11672）把针状高斯当 artifact 压制。定义：
    erank = exp(-Σ p_i log p_i),   p_i = λ_i / Σ λ_j,  λ_i = s_i²
各向同性时 erank=3，针状时 erank→1。正则项是把 erank 往上推。

本文件只提供 loss 项，训练循环在 train_rank.py 里通过 monkey-patch 注入，
**不改官方 train.py**（项目惯例）。

判据写在 docs/rank_premise.md，跑前已写死，事后不改。
"""
import torch


def effective_rank(scaling, eps=1e-12):
    """scaling: (N,3) 激活后的 scale（即 gaussians.get_scaling）。返回 (N,)。

    λ_i = s_i² 是协方差的特征值（3DGS 的协方差是 R diag(s²) Rᵀ，
    旋转不改变特征值，所以只看 scale 就够）。
    """
    lam = scaling ** 2
    p = lam / lam.sum(dim=1, keepdim=True).clamp(min=eps)
    ent = -(p * torch.log(p.clamp(min=eps))).sum(dim=1)
    return torch.exp(ent)


def rank_loss(scaling, target=3.0):
    """把 effective rank 往 target 推的正则项（越针状惩罚越大）。

    用 (target - erank) 的均值而非平方：平方会让已经接近各向同性的高斯
    几乎不受力，而针状高斯受力过猛，梯度尺度差两个量级。线性项更均衡。
    clamp(min=0) 是因为 erank 上界就是 3，超不过 target。
    """
    er = effective_rank(scaling)
    return (target - er).clamp(min=0.0).mean()
