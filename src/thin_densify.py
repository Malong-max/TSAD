"""脊区自适应致密化：对投影落在细长掩膜内的高斯降低致密化梯度阈值。

为什么是这个方向（对齐失败之后的修正）：
  `thin_align` 的瑞利商对齐被实测反向推翻（hall_E oracle 上界 recall
  −0.0431，λ 降 5 倍只缩小 12%，无剂量反应）。错因是把"压掉 72% 针状
  高斯只掉 0.129 dB"读成了"针状没用好"，而它本来就是在说**针状对细线
  重建不重要**。所以不改形状，改数量。
  依据：A1' 扣掉对比度混杂后剩 0.1045 残差，诊断归因"位置抖动、断开"，
  断开指向细线上高斯数量不足。

机制假设（本脚本的诊断部分就是为了验证它，不是假定它成立）：
  细高斯投影像素少，且各视角把它往不同方向推，屏幕梯度**相互抵消**，
  天然达不到全局 densify_grad_threshold —— 最需要加密处最难加密。

与上一轮 `adaptive_density.py` 的区别：那一版按**高斯尺度**降阈值
（thr_i 随 s_i 缩放），在带噪位姿设定下三指标同向变差。本版按**是否
投影到脊掩膜内**降阈值，且位姿是干净的。两者的失败原因不互相迁移。

三个必须守的实现约束（前一轮踩过）：
  1 分别拦 densify_and_clone / densify_and_split，**不能**拦外层
    densify_and_prune —— clone 会增加高斯数，prune 层按旧长度算的阈值
    会静默对到错误的高斯上。
  2 clone 内部是 `norm(grads, dim=-1) >= thr`，左边是 (N,)，所以 thr
    必须是 (N,)；传 (N,1) 会广播成 (N,N) 再 IndexError。
  3 只降不升（non-ridge 保持原阈值）。抬高任何高斯的阈值等于削弱监督，
    前几轮的失败里有两次是这么来的。
"""
import numpy as np
import torch

STATE = dict(cams=None, cache=None, scale=0.5, views=8, diag_done=0,
             log=[])


def ridge_mask(gaussians, cams, cache, k_views=8, rng=None):
    """哪些高斯投影落在某个视角的细长掩膜内。返回 (N,) bool。

    现场算、不跨致密化维护状态：高斯数在 clone/split/prune 时会变，
    维护 (N,) 计数张量需要在官方每一处索引操作里同步，极易静默错位。
    代价是每次致密化多 k_views 次投影+查表，约 100 iter 一次，可忽略。
    """
    import thin_align as TA
    n = gaussians.get_xyz.shape[0]
    dev = gaussians.get_xyz.device
    hit = torch.zeros(n, dtype=torch.bool, device=dev)
    if not cams:
        return hit
    rng = rng or np.random.default_rng(0)
    pick = rng.choice(len(cams), size=min(k_views, len(cams)),
                      replace=False)
    with torch.no_grad():
        for i in pick:
            cam = cams[int(i)]
            if cam.image_name not in cache:
                continue
            m = cache[cam.image_name][0]
            tz, u, v = TA.project_centers(gaussians.get_xyz, cam)
            H, W = m.shape
            iu, iv = u.round().long(), v.round().long()
            ok = (tz > 0.2) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
            if not bool(ok.any()):
                continue
            mt = TA._as_tensor(m, dev, cache, cam.image_name, 'm')
            sub = torch.zeros_like(hit)
            sub[ok] = mt[iv[ok], iu[ok]]
            hit |= sub
    return hit


def diagnose(it, gaussians, grads, max_grad, rmask, scale, cache):
    """验证"脊区高斯屏幕梯度抵消、达不到阈值"这个机制假设。

    这不是装饰性日志，是本轮方法的立论依据 —— 上一轮正是因为把诊断读反
    才做错了方向。四个要回答的问题：
      Q1 脊区高斯占多少？（若本来就占 20%+，"数量不足"就不成立）
      Q2 脊区梯度中位 vs 非脊区？（假设成立则脊区显著更低）
      Q3 默认阈值下脊区被选中的比例 vs 非脊区？（假设成立则脊区远低）
      Q4 降阈值后多出多少个？（这是方法实际能动的量；若本来就都超阈值，
         降阈值不会有任何效果，方法等于空操作）
    """
    g = torch.norm(grads, dim=-1)
    n = g.numel()
    nr = int(rmask.sum())
    if nr == 0 or nr == n:
        return None
    gr, gn = g[rmask], g[~rmask]
    sel_r = float((gr >= max_grad).float().mean())
    sel_n = float((gn >= max_grad).float().mean())
    sel_r2 = float((gr >= max_grad * scale).float().mean())
    d = dict(it=int(it), n=n, n_ridge=nr, pct_ridge=100.0 * nr / n,
             g_med_ridge=float(gr.median()), g_med_non=float(gn.median()),
             ratio=float(gr.median() / (gn.median() + 1e-20)),
             sel_ridge_pct=100.0 * sel_r, sel_non_pct=100.0 * sel_n,
             sel_ridge_lowered_pct=100.0 * sel_r2,
             extra_picked=int(((gr >= max_grad * scale)
                               & (gr < max_grad)).sum()))
    STATE['log'].append(d)
    print('[rdens] it=%d N=%d 脊区=%d(%.2f%%) | 梯度中位 脊%.3e 非脊%.3e '
          '(比值%.3f) | 默认阈值选中 脊%.2f%% 非脊%.2f%% | 降阈值后脊%.2f%% '
          '(多选 %d 个)'
          % (d['it'], d['n'], d['n_ridge'], d['pct_ridge'],
             d['g_med_ridge'], d['g_med_non'], d['ratio'],
             d['sel_ridge_pct'], d['sel_non_pct'],
             d['sel_ridge_lowered_pct'], d['extra_picked']), flush=True)
    return d


def install(gaussians, cams, cache, scale=0.5, views=8, diag_every=5):
    """给 densify_and_clone / densify_and_split 换上逐高斯阈值。

    scale<1 只对脊区生效，非脊区保持原阈值（只降不升）。
    scale=1.0 精确退化为官方行为，可作消融的对照点。
    """
    import thin_align  # noqa: F401  确保 _as_tensor 的 GPU 缓存共用
    STATE.update(cams=cams, cache=cache, scale=scale, views=views)
    cls = type(gaussians)
    orig_clone = cls.densify_and_clone
    orig_split = cls.densify_and_split
    ctr = dict(n=0, rmask=None, it=0)

    def _thr(self, grads, grad_threshold, first):
        """每轮致密化只算一次 rmask，clone 与 split 共用同一份。"""
        if first:
            ctr['n'] += 1
            ctr['rmask'] = ridge_mask(self, STATE['cams'], STATE['cache'],
                                      STATE['views'])
            if ctr['n'] % diag_every == 1:
                diagnose(ctr['n'], self, grads, grad_threshold,
                         ctr['rmask'], STATE['scale'], STATE['cache'])
        rm = ctr['rmask']
        if rm is None:
            return grad_threshold
        # 长度必须跟官方那一侧的比较对象对齐，两个函数不一样：
        #   clone: `norm(grads, dim=-1)` -> (N_old,)
        #   split: `padded_grad` -> (n_init_points,) = **clone 之后**的高斯数
        # rmask 算在 clone 之前，长度 N_old。所以 split 要 pad，
        # 多出来的那些是 clone 刚生成的，一律给原阈值（不降）——
        # 只降不升，且不猜新高斯与 rmask 的索引对应关系。
        n = self.get_xyz.shape[0]
        thr = torch.full((n,), float(grad_threshold),
                         device=grads.device, dtype=torch.float32)
        k = min(rm.numel(), n)
        idx = torch.nonzero(rm[:k], as_tuple=True)[0]
        thr[idx] = float(grad_threshold) * STATE['scale']
        return thr

    def new_clone(self, grads, grad_threshold, scene_extent, *a, **kw):
        return orig_clone(self, grads, _thr(self, grads, grad_threshold,
                                            True), scene_extent, *a, **kw)

    def new_split(self, grads, grad_threshold, scene_extent, *a, **kw):
        return orig_split(self, grads, _thr(self, grads, grad_threshold,
                                            False), scene_extent, *a, **kw)

    cls.densify_and_clone = new_clone
    cls.densify_and_split = new_split
    print('[rdens] 已安装：脊区阈值 x%.3f，每轮采样 %d 个视角'
          % (scale, views), flush=True)
