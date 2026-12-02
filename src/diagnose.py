# -*- coding: utf-8 -*-
"""实验诊断：确认基线是否正确复现、训练与评测分辨率是否匹配

## 为什么需要这个脚本

A0 是**未经任何修改的原版 3DGS**。按官方协议在 bicycle 上，它应该复现
论文发表的 24.99 dB。但 eval_masked 实测只给出 21.30 dB，低 3.7 dB。

基线本身不对，任何方法对比都失去意义 —— 这比"方法有没有效"更要紧，
必须先定位。

## 最可能的原因：分辨率错配

Mip-NeRF360 的 bicycle 原图是 4946x3286（1625 万像素），官方协议要求
室外场景用 images_4（1237x822，102 万像素）训练和评测。

若训练用了 images_4，而评测误用默认的全分辨率 images，相当于在低分辨率
训练的模型上做 4 倍超分辨渲染 —— 高斯是为 102 万像素尺度优化的，放大到
1625 万像素会大面积失真，PSNR 暴跌。这与观测到的 21.30 dB 吻合。

## 本脚本的判定逻辑（金标准）

官方 render.py 通过 get_combined_args 从 cfg_args 读取训练时记录的 images
与 resolution，因此它渲染的分辨率**必然与训练一致**，不存在人为传错参数
的可能。再用官方 metrics.py 算指标，就是文献口径的真值。

- 官方链路给出 ~24.99  → 训练正确，问题在 eval_masked 的调用参数（漏了 -i）
- 官方链路同样偏低     → 训练本身有问题（分辨率/迭代/数据源），需重训

用法（在项目根目录）：
    python src/diagnose.py
    python src/diagnose.py --exps A0_bicycle A3_bicycle
"""
import os
import re
import sys
import json
import argparse
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, 'gaussian-splatting')
PY = sys.executable

# 基准值的可信度分级 —— 判定基线是否复现时，只有 VERIFIED 的值能当硬判据。
#
# VERIFIED（已核实，来源见下）：数据集级均值
#   Mip-NeRF360 9 场景平均 PSNR = 27.21
#     来源：3DGS 原论文 Table 1，"Ours-30K" 在 Mip-NeRF360 上 27.21 dB / 0.214 LPIPS
#     （经 arxiv.org/abs/2308.04079 的 alphaxiv 摘要页交叉确认）
#   另有 NeuralGS (arXiv 2503.23162, Table 1) 报 3DGS 在 Mip-NeRF360 为
#     27.51 / SSIM 0.813 / LPIPS 0.222 —— 与 27.21 的差异来自实现与设置不同，
#     所以数据集级均值本身也有 ±0.3 的浮动区间，只能当粗略参照。
#
# UNVERIFIED（未核实，仅作参考，不作为通过/失败判据）：单场景值
#   bicycle=24.99 等 per-scene 数字来自记忆，本轮检索未能从公开来源确认，
#   因此下面这些值只用于"量级是否离谱"的提示，不能用来断言基线不对。
#   真要判定，唯一可靠的办法是让官方 render.py + metrics.py 自己跑一遍，
#   它会从 cfg_args 读取训练时的分辨率，不存在人为传错的可能。
OFFICIAL_DATASET_PSNR = {'m360': 27.21, 'tandt': 23.75, 'db': 29.42}
OFFICIAL_PSNR_UNVERIFIED = {
    'bicycle': 24.99, 'garden': 26.41, 'stump': 26.55, 'bonsai': 30.64,
    'kitchen': 29.85, 'room': 30.50, 'counter': 28.66,
    'truck': 26.15, 'train': 21.09,
}
# 兼容旧调用名
OFFICIAL_PSNR = OFFICIAL_PSNR_UNVERIFIED


def _utf8_env():
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    return env


def read_cfg_args(exp_dir):
    """读取训练时记录的配置（官方 train.py 自动写入）

    官方写的是 `Namespace(source_path='...', images='images_4', ...)`，
    **不是** dict 字面量，所以 ast.literal_eval 必然抛 ValueError。
    旧实现把异常吞掉后返回 {'_raw': ...}，于是 cfg.get('images') 得到
    None —— 训练分辨率这个最关键的判据静默丢失，只能靠推理猜。
    这里改成剥掉 Namespace( ) 外壳再解析，并让失败显式可见。
    """
    p = os.path.join(exp_dir, 'cfg_args')
    if not os.path.exists(p):
        return None, p
    with open(p, encoding='utf-8') as f:
        raw = f.read().strip()

    import ast
    body = raw
    if body.startswith('Namespace(') and body.endswith(')'):
        body = body[len('Namespace('):-1]
    try:
        # dict(...) 形式：把 key=value 逐项安全求值。
        # 注意 globals 必须提供 dict，否则会 NameError（空 __builtins__
        # 把 dict 一起屏蔽了，解析必然失败）。
        node = ast.parse('dict(%s)' % body, mode='eval')
        val = eval(compile(ast.fix_missing_locations(node), '<cfg>', 'eval'),
                   {'__builtins__': {'dict': dict}}, {})
        return dict(val), p
    except Exception as e:
        print('      !! cfg_args 解析失败 ({}): {}'.format(type(e).__name__, e))
        print('         原始内容: {}'.format(raw[:200]))
        return {'_raw': raw, '_parse_error': str(e)}, p


def ply_vertex_count(path):
    """只读 ply 头部拿点数，不加载整个文件（点云有几百 MB）"""
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            head = f.read(8192)
        m = re.search(rb'element vertex (\d+)', head)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def find_ply(exp_dir, iteration):
    d = os.path.join(exp_dir, 'point_cloud')
    if not os.path.isdir(d):
        return None, []
    avail = sorted(os.listdir(d))
    p = os.path.join(d, 'iteration_{}'.format(iteration), 'point_cloud.ply')
    if os.path.exists(p):
        return p, avail
    # 退化：取最大迭代号
    if avail:
        last = avail[-1]
        p2 = os.path.join(d, last, 'point_cloud.ply')
        return (p2 if os.path.exists(p2) else None), avail
    return None, avail


def run(cmd, cwd, tag):
    print('\n$ ' + ' '.join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=_utf8_env(),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = r.stdout.decode('utf-8', 'replace')
    print('  [{}] rc={}'.format(tag, r.returncode))
    tail = [ln for ln in out.splitlines() if ln.strip()][-25:]
    for ln in tail:
        print('    ' + ln)
    return r.returncode, out


def official_metrics(exp_dir):
    """跑官方 render.py + metrics.py，得到文献口径的真值"""
    name = os.path.basename(exp_dir)
    rc1, _ = run([PY, 'render.py', '-m', os.path.join(ROOT, exp_dir),
                  '--skip_train'], cwd=REPO, tag='render:' + name)
    if rc1 != 0:
        return None, '官方 render.py 失败 rc={}'.format(rc1)

    results = os.path.join(exp_dir, 'results.json')
    if os.path.exists(results):
        os.remove(results)
    rc2, out = run([PY, 'metrics.py', '-m', os.path.join(ROOT, exp_dir)],
                   cwd=REPO, tag='metrics:' + name)
    if not os.path.exists(results):
        return None, '官方 metrics.py 未产出 results.json (rc={})'.format(rc2)
    with open(results, encoding='utf-8') as f:
        d = json.load(f)
    # results.json 形如 {"ours_30000": {"SSIM":..,"PSNR":..,"LPIPS":..}}
    for k, v in d.items():
        if isinstance(v, dict) and 'PSNR' in v:
            return {'method': k, 'PSNR': v['PSNR'], 'SSIM': v['SSIM'],
                    'LPIPS': v.get('LPIPS')}, None
    return None, 'results.json 结构异常: {}'.format(list(d.keys()))


def diagnose(exp_dir, iteration, skip_official):
    name = os.path.basename(exp_dir)
    print('\n' + '=' * 78)
    print('诊断 {}'.format(exp_dir))
    print('=' * 78)

    info = {'exp': exp_dir, 'name': name}

    # --- 1. 训练配置 ---
    cfg, cfg_path = read_cfg_args(exp_dir)
    if cfg is None:
        print('\n[1] cfg_args 不存在：{}  <- 无法确认训练分辨率'.format(cfg_path))
        info['cfg_args'] = 'MISSING'
    else:
        print('\n[1] cfg_args（训练时记录，render.py 会照此渲染）')
        for k in ('source_path', 'images', 'resolution', 'sh_degree',
                  'eval', 'white_background'):
            if k in cfg:
                print('      {:<18}= {}'.format(k, cfg[k]))
        info['cfg_args'] = {k: cfg.get(k) for k in
                            ('source_path', 'images', 'resolution',
                             'sh_degree', 'eval')}

    # --- 2. 点云规模 ---
    ply, avail = find_ply(exp_dir, iteration)
    n = ply_vertex_count(ply) if ply else None
    print('\n[2] point_cloud')
    print('      可用迭代 : {}'.format(avail if avail else '（无）'))
    print('      高斯数量 : {}'.format(n if n else '未找到 ply'))
    info['n_gaussians'] = n
    info['ply_iterations'] = avail

    # --- 3. eval_masked 的评测口径 ---
    ev = os.path.join(exp_dir, 'eval_masked.json')
    if os.path.exists(ev):
        with open(ev, encoding='utf-8') as f:
            d = json.load(f)
        c, a = d.get('config') or {}, d.get('agg') or {}
        print('\n[3] eval_masked.json 记录的评测口径')
        print('      images      = {}   <- 关键'.format(c.get('images')))
        print('      resolution  = {}'.format(c.get('resolution')))
        print('      render_hw   = {}'.format(c.get('render_hw')))
        print('      psnr_all    = {:.4f}'.format(a.get('psnr_all') or -1))
        info['eval_masked'] = {
            'images': c.get('images'), 'resolution': c.get('resolution'),
            'render_hw': c.get('render_hw'),
            'psnr_all': a.get('psnr_all'),
            'psnr_in_w': a.get('psnr_in_w'),
            'psnr_ctrl_w': a.get('psnr_ctrl_w'),
        }
        rhw = c.get('render_hw')
        if not rhw and a.get('per_view'):
            rhw = (a['per_view'][0] or {}).get('render_hw')
        if not c.get('images') and not rhw:
            print('      !! 未记录 images 与 render_hw：这是旧版 eval_masked 产出，')
            print('         无法确认评测分辨率。请用更新后的脚本重跑评测。')
    else:
        print('\n[3] eval_masked.json 不存在')

    # --- 4. 官方链路复核（金标准）---
    if skip_official:
        print('\n[4] 跳过官方 render+metrics 复核（--skip-official）')
        return info

    print('\n[4] 官方 render.py + metrics.py 复核（金标准）')
    m, err = official_metrics(exp_dir)
    if m is None:
        print('      失败：{}'.format(err))
        info['official'] = {'error': err}
        return info

    print('\n      官方口径结果：PSNR {:.4f}  SSIM {:.4f}  LPIPS {:.4f}'
          .format(m['PSNR'], m['SSIM'], m['LPIPS'] or -1))
    info['official'] = m

    scene = re.sub(r'^A\d+_', '', name)

    # ---- 判据 1（核心）：eval_masked 与官方链路是否自洽 ----
    # 这是最可靠的判据，因为它不依赖任何外部发表值：同一份点云，
    # 官方 render+metrics 走 cfg_args 记录的分辨率，eval_masked 走
    # 命令行传入的分辨率。两者若差很多，说明 eval_masked 传错了参数，
    # 掩膜指标全部失真。
    em = info.get('eval_masked') or {}
    if em.get('psnr_all'):
        gap = em['psnr_all'] - m['PSNR']
        print('\n      eval_masked psnr_all {:.4f} vs 官方链路 {:.4f}，差 {:+.2f} dB'
              .format(em['psnr_all'], m['PSNR'], gap))
        if abs(gap) > 0.5:
            print('      => 两条链路不一致！说明 eval_masked 的 images/resolution')
            print('         与训练时不同，掩膜内/对照区指标全部失真，必须重跑评测。')
            print('         修复：评测时加 -i <与训练相同的目录>，且不额外加 -r。')
            info['verdict_mismatch'] = True
        else:
            print('      => 两条链路自洽，评测口径正确。')
            info['verdict_mismatch'] = False

    # ---- 判据 2（参考）：分辨率是否与官方协议一致 ----
    rhw = em.get('render_hw')
    if not rhw and (info.get('eval_masked')):
        rhw = info['eval_masked'].get('render_hw')
    cfg = info.get('cfg_args') or {}
    tr_images = cfg.get('images') if isinstance(cfg, dict) else None
    print('\n      训练 images 目录 = {}   评测 render_hw = {}'.format(
        tr_images, rhw))

    # ---- 判据 3（仅提示，不作判据）：与未核实的 per-scene 发表值对比 ----
    ref = OFFICIAL_PSNR_UNVERIFIED.get(scene)
    if ref:
        diff = m['PSNR'] - ref
        print('\n      [参考·未核实] 记忆中 {} 发表值约 {:.2f}，实测 {:.2f}，'
              '差 {:+.2f} dB'.format(scene, ref, m['PSNR'], diff))
        print('      注意：此 per-scene 值本轮未能从公开来源核实，仅供量级参考。')
        print('      真正判断基线是否正常，以【判据 1 两链路自洽】+【判据 2 分辨率')
        print('      与官方协议一致】为准，不要单凭与这个数的差距下结论。')
        if diff < -2.0:
            info['hint_baseline_low'] = round(-diff, 2)
            print('      => 差距较大，优先怀疑分辨率不匹配（判据 2），')
            print('         其次才是训练本身的问题。')
    return info


def main():
    ap = argparse.ArgumentParser(description='实验诊断')
    ap.add_argument('--exps', nargs='+',
                    default=['output/A0_bicycle', 'output/A3_bicycle'],
                    help='要诊断的实验目录（相对项目根）')
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--skip-official', action='store_true',
                    help='跳过官方 render+metrics 复核（省时，但拿不到金标准）')
    ap.add_argument('--out', default='results/diagnose.json')
    args = ap.parse_args()

    if not os.path.isdir(REPO):
        print('找不到 {}'.format(REPO))
        return 2

    results = []
    for e in args.exps:
        e = e.replace('\\', '/')
        if not os.path.isabs(e):
            e = os.path.join(ROOT, e).replace('\\', '/')
        if not os.path.isdir(e):
            print('\n!! 目录不存在，跳过：{}'.format(e))
            continue
        results.append(diagnose(e, args.iteration, args.skip_official))

    out = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print('\n\n诊断结果已写入 {}'.format(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
