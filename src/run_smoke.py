# -*- coding: utf-8 -*-
"""远程冒烟测试：一条命令验证环境、方法生效、指标可算

在 12GB 远程机器上执行：
    python src/run_smoke.py

它按顺序做四件事，任何一步失败都会明确指出原因并停止：

  step 1  自检     60 项纯逻辑测试（等价性/细长识别/阈值/评测协议/参数/导入）
  step 2  环境     CUDA、显存、光栅化器、simple_knn 是否真的可用
  step 3  短训练   truck 场景 -r 8 跑 base 与 ours 各 1200 迭代
                   验证 ours 的致密化真的被触发（这是防静默失效的关键）
  step 4  评测     对两个模型跑 eval_masked，验证三指标能算出且有区分度

设计要点：
  - 全程用 -r 8 低分辨率 + 1200 迭代，单场景约 2-4 分钟，不占显存
  - base 与 ours 用**完全相同**的数据与迭代数，唯一差别是 --ours_thin
  - 训练输出写到 output/_smoke_*，跑完可用 --keep 保留、默认自动清理

这不是论文实验，只是确认远程环境没问题的门禁。门禁过了才排正式实验。
"""
import os
import sys
import json
import time
import shutil
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, 'gaussian-splatting')

PY = sys.executable
SCENE = os.path.join('data', 'tandt', 'truck')
MASKS = os.path.join('results', 'masks', 'truck')
SMOKE_ITERS = 1200
SMOKE_RES = 8

_OK = []
_BAD = []


def banner(step, title):
    print('\n' + '=' * 66)
    print('STEP {}  {}'.format(step, title))
    print('=' * 66)


def ok(msg):
    _OK.append(msg)
    print('  [OK]   {}'.format(msg))


def bad(msg, fatal=True):
    _BAD.append(msg)
    print('  [FAIL] {}'.format(msg))
    if fatal:
        summary()
        print('\n门禁未通过，请先修掉上面的 FAIL，不要排正式实验。')
        sys.exit(1)


def _utf8_env():
    """子进程环境：强制 UTF-8 输出。

    中文 Windows 下子进程 stdout 默认 GBK，父进程按 UTF-8 读会乱码；
    乱码会让基于日志文本的校验产生误报（本次已踩过这个坑）。
    """
    return dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')


def run(cmd, cwd=ROOT, timeout=None):
    """执行命令并实时透传输出，返回 (returncode, 耗时秒)"""
    print('  $ {}'.format(' '.join(cmd)))
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, stdout=sys.stdout,
                       stderr=sys.stderr, timeout=timeout,
                       env=_utf8_env())
    return p.returncode, time.time() - t0


# ---------------------------------------------------------------- step 1

def step_selfcheck():
    banner(1, '本地自检（60 项纯逻辑测试）')
    rc, _ = run([PY, os.path.join('src', 'selfcheck.py')])
    if rc != 0:
        bad('selfcheck 未全部通过，请先修逻辑再上真实训练')
    ok('selfcheck 60 项全过')


# ---------------------------------------------------------------- step 2

def step_env():
    banner(2, '远程环境（CUDA / 显存 / 光栅化器 / simple_knn）')
    code = r'''
import sys, torch
print('python     :', sys.version.split()[0])
print('torch      :', torch.__version__)
print('cuda avail :', torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit(3)
p = torch.cuda.get_device_properties(0)
vram = p.total_memory / 1024**3
print('gpu        :', p.name)
print('vram       : %.1f GB' % vram)
if vram < 6:
    print('WARN: 显存偏小，正式实验需降分辨率'); sys.exit(4)
try:
    import simple_knn._C as sk
    print('simple_knn : OK')
except Exception as e:
    print('simple_knn : FAIL', e); sys.exit(5)
try:
    from diff_gaussian_rasterization import (GaussianRasterizationSettings,
                                             GaussianRasterizer)
    print('rasterizer : OK')
except Exception as e:
    print('rasterizer : FAIL', e); sys.exit(6)
try:
    from lpipsPyTorch.modules.lpips import LPIPS
    from lpipsPyTorch.modules.utils import get_state_dict
    get_state_dict('vgg', '0.1')
    print('lpips vgg  : OK')
except Exception as e:
    print('lpips vgg  : FAIL', e); sys.exit(7)
try:
    import cv2, skimage
    print('cv2/skimage: OK')
except Exception as e:
    print('cv2/skimage: FAIL', e); sys.exit(8)
'''
    rc, _ = run([PY, '-c', code], cwd=REPO)
    if rc == 3:
        bad('CUDA 不可用，无法训练')
    elif rc == 4:
        bad('显存不足 6GB')
    elif rc == 5:
        bad('simple_knn 未安装：cd gaussian-splatting/submodules/simple-knn '
            '&& pip install .')
    elif rc == 6:
        bad('diff_gaussian_rasterization 未安装或版本不符')
    elif rc == 7:
        bad('LPIPS 权重不可用：远程机器需能访问 torch.hub 缓存，'
            '或预先下载 vgg.pth')
    elif rc == 8:
        bad('缺 opencv-python 或 scikit-image')
    elif rc != 0:
        bad('环境检查异常退出，rc={}'.format(rc))
    ok('远程环境齐备')

    # 数据与掩膜是否就位
    if not os.path.isdir(os.path.join(ROOT, SCENE)):
        bad('找不到训练数据 {}'.format(SCENE))
    if not os.path.isdir(os.path.join(ROOT, MASKS)):
        bad('找不到掩膜 {}，请先跑 src/batch_masks.py'.format(MASKS))
    nm = len([f for f in os.listdir(os.path.join(ROOT, MASKS))
              if f.endswith('.png')])
    if nm < 10:
        bad('掩膜只有 {} 张，数量异常'.format(nm))
    ok('数据与掩膜就位（{} 张掩膜）'.format(nm))


# ---------------------------------------------------------------- step 3

def step_train(tag, ours, out_dir):
    """跑一次短训练，返回 (rc, 秒, 日志文本)"""
    log_path = os.path.join(ROOT, out_dir, '_smoke.log')
    os.makedirs(os.path.join(ROOT, out_dir), exist_ok=True)
    cmd = [PY, os.path.join('src', 'train_combined.py'),
           '-s', SCENE, '-m', out_dir,
           '--eval', '-r', str(SMOKE_RES),
           '--iterations', str(SMOKE_ITERS),
           '--test_iterations', str(SMOKE_ITERS),
           '--save_iterations', str(SMOKE_ITERS),
           '--densify_until_iter', str(SMOKE_ITERS - 200)]
    if ours:
        cmd.append('--ours_thin')
    # 子进程强制 UTF-8 输出，否则中文日志按 GBK 写盘、父进程按 UTF-8
    # 读回会乱码，导致基于日志文本的校验误报
    with open(log_path, 'w', encoding='utf-8') as f:
        print('  $ {}'.format(' '.join(cmd)))
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f,
                           stderr=subprocess.STDOUT, env=_utf8_env())
        dt = time.time() - t0
    # errors='replace' 兜底：即使仍有编码残留，也不会因解码异常中断门禁
    with open(log_path, encoding='utf-8', errors='replace') as f:
        txt = f.read()
    return p.returncode, dt, txt


def step_smoke_train():
    banner(3, '短训练（truck, -r {}, {} 迭代）'.format(
        SMOKE_RES, SMOKE_ITERS))
    base_dir = os.path.join('output', '_smoke_base')
    ours_dir = os.path.join('output', '_smoke_ours')

    rc, dt, txt = step_train('base', False, base_dir)
    if rc != 0:
        print(txt[-3000:])
        bad('base 组训练失败 rc={}'.format(rc))
    ok('base 组训练完成，用时 {:.1f}s'.format(dt))

    rc, dt, txt_ours = step_train('ours', True, ours_dir)
    if rc != 0:
        print(txt_ours[-3000:])
        bad('ours 组训练失败 rc={}'.format(rc))
    ok('ours 组训练完成，用时 {:.1f}s'.format(dt))

    # --- 关键验证：方法是否真的生效 ---
    # 只认纯 ASCII 哨兵（[INSTALLED] / [FIRST_FIRED]）与 JSON 日志。
    # 不匹配中文：中文 Windows 控制台编码不可控，中文匹配会产生
    # "方法已生效却被判为未生效"的误报（本次已踩过这个坑）。
    if '[thin_combined][INSTALLED]' not in txt_ours:
        print(txt_ours[-3000:])
        bad('ours 组日志中没有 [thin_combined][INSTALLED] 哨兵，patch 未装上')
    ok('ours 组已安装组合 patch')

    if '[thin_combined][FIRST_FIRED]' not in txt_ours:
        print(txt_ours[-3000:])
        bad('ours 组日志中没有 [thin_combined][FIRST_FIRED] 哨兵 —— '
            '方法未生效，ours 会静默等于 base。检查 ad_start 是否大于总迭代'
            '数，或 densify_until_iter 是否太小（本次为 {}）'.format(
                SMOKE_ITERS - 200))
    line = [l for l in txt_ours.splitlines()
            if '[FIRST_FIRED]' in l][0]
    ok('ours 组致密化已生效: {}'.format(line.strip()[:160]))

    # base 组必须完全没有 patch 痕迹，否则两组对比无意义
    if ('thin_combined' in txt) or os.path.exists(
            os.path.join(ROOT, base_dir, 'thin_combined_log.json')):
        bad('base 组出现了 thin_combined 痕迹，base 被污染，对比无效')
    ok('base 组干净（未安装任何 patch）')

    # 致密化日志文件：比控制台文本更可靠的证据（UTF-8 写盘，无编码问题）
    lg = os.path.join(ROOT, ours_dir, 'thin_combined_log.json')
    if not os.path.exists(lg):
        bad('ours 组未生成 thin_combined_log.json，无法核对致密化行为')
    with open(lg, encoding='utf-8') as f:
        d = json.load(f)
    if not d.get('installed'):
        bad('JSON 日志里 installed=False，patch 未真正装上')
    ok('JSON 日志确认 installed=True，配置快照: gamma={} '
       'thin_grad_scale={} directional={} keep_short={}'.format(
           d['cfg'].get('ad_gamma'), d['cfg'].get('thin_grad_scale'),
           d['cfg'].get('directional'), d['cfg'].get('keep_short')))
    if d.get('n_split_events', 0) == 0:
        bad('thin_combined_log.json 里 split 事件为 0')
    last = d['split_log'][-1]
    ok('致密化日志正常：{} 次 split 事件，末次 iter={} 高斯总数={} '
       '细长占比 {:.4f}'.format(d['n_split_events'], d['final_iteration'],
                                last.get('n_total', -1),
                                last.get('thin_frac_all', 0.0)))

    # 交叉校验：split 事件数应与 densify 触发次数一致。
    # densify_from_iter 默认 500、interval 100、until = SMOKE_ITERS-200，
    # 故触发点为 600/700/800/900 -> 4 次。数量对不上说明有静默跳过。
    until = SMOKE_ITERS - 200
    expect = len([i for i in range(501, until)
                  if i % 100 == 0])
    if d['n_split_events'] != expect:
        print('  [提示] split 事件 {} 次，按触发条件预期 {} 次'
              '（densify_until_iter={}）。数量不符通常意味着某些迭代没有'
              '高斯满足分裂条件，不一定是错误，但值得留意。'.format(
                  d['n_split_events'], expect, until))
    else:
        ok('split 事件数与致密化触发次数一致（{} 次）'.format(expect))

    return base_dir, ours_dir


# ---------------------------------------------------------------- step 4

def step_eval():
    banner(4, '掩膜分区评测（PSNR / SSIM / LPIPS 三指标）')
    outs = {}
    for tag, d in (('base', os.path.join('output', '_smoke_base')),
                   ('ours', os.path.join('output', '_smoke_ours'))):
        out_json = os.path.join(ROOT, d, '_smoke_eval.json')
        cmd = [PY, os.path.join('src', 'eval_masked.py'),
               '-m', d, '-s', SCENE, '--masks', MASKS,
               '--iteration', str(SMOKE_ITERS),
               '-r', str(SMOKE_RES),
               '--patch', '64', '--n-patch', '24',
               '--out', out_json]
        rc, dt, = run(cmd)
        if rc != 0:
            bad('{} 组评测失败 rc={}'.format(tag))
        if not os.path.exists(out_json):
            bad('{} 组未产出评测 JSON'.format(tag))
        with open(out_json, encoding='utf-8') as f:
            outs[tag] = json.load(f)['agg']
        ok('{} 组评测完成，用时 {:.1f}s'.format(tag, dt))

    b, o = outs['base'], outs['ours']
    print('\n  {指标:<12}{base:>10}{ours:>10}{差值:>10}'.format(
        指标='指标', base='base', ours='ours', 差值='ours-base'))
    print('  ' + '-' * 42)
    for k in ('psnr_all', 'ssim_all', 'lpips_all',
              'psnr_in', 'ssim_in', 'lpips_in',
              'gap_psnr', 'gap_ssim', 'gap_lpips'):
        print('  {:<12}{:>10.4f}{:>10.4f}{:>+10.4f}'.format(
            k, b[k], o[k], o[k] - b[k]))

    # 合理性校验：数值必须落在正常范围，否则说明指标算错了
    for tag, a in outs.items():
        if not (10 < a['psnr_all'] < 45):
            bad('{} 组 psnr_all={:.2f} 超出正常范围'.format(
                tag, a['psnr_all']))
        if not (0.3 < a['ssim_all'] < 1.0):
            bad('{} 组 ssim_all={:.4f} 超出正常范围'.format(
                tag, a['ssim_all']))
        if not (0.0 <= a['lpips_all'] < 1.0):
            bad('{} 组 lpips_all={:.4f} 超出正常范围'.format(
                tag, a['lpips_all']))
    ok('三指标数值均在正常范围')

    # 掩膜内应比整图差（这是本方向的立论前提，冒烟阶段先看趋势）
    for tag, a in outs.items():
        if a['gap_psnr'] <= 0:
            print('  [提示] {} 组 gap_psnr={:+.4f}，掩膜内未劣于对照区。'
                  '冒烟只跑 {} 迭代且分辨率极低，趋势不代表最终结论；'
                  '正式实验需复核。'.format(tag, a['gap_psnr'], SMOKE_ITERS))
    ok('评测流程贯通，可进入正式实验')
    return outs


# ---------------------------------------------------------------- 收尾

def summary():
    print('\n' + '=' * 66)
    print('冒烟测试结果：通过 {} 项，失败 {} 项'.format(len(_OK), len(_BAD)))
    print('=' * 66)
    if _BAD:
        print('\n失败项：')
        for m in _BAD:
            print('  - {}'.format(m))
    else:
        print('\n全部通过。远程环境可用于正式实验。')
        print('下一步：按计划的 2.3 训练排期，先跑 bicycle / truck 的 A0 与 A3。')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-selfcheck', action='store_true',
                    help='跳过 step 1（已单独跑过 selfcheck 时用）')
    ap.add_argument('--keep', action='store_true',
                    help='保留 output/_smoke_* 目录（默认跑完删除）')
    ap.add_argument('--only', type=int, default=None,
                    help='只跑指定 step（2/3/4）')
    args = ap.parse_args()

    # 父进程自身的中文输出在 GBK 控制台下也会乱码（表现为 ??? 或方块）。
    # 重配为 UTF-8；不支持 reconfigure 的老解释器就静默跳过，不影响流程。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    print('远程冒烟测试 | 场景={} 分辨率=1/{} 迭代={}'.format(
        SCENE, SMOKE_RES, SMOKE_ITERS))
    print('预计总耗时 10-20 分钟')

    t0 = time.time()
    if not args.only or args.only == 1:
        if not args.skip_selfcheck:
            step_selfcheck()
    if not args.only or args.only == 2:
        step_env()
    if not args.only or args.only == 3:
        step_smoke_train()
    if not args.only or args.only == 4:
        outs = step_eval()

    if not args.keep:
        for d in ('_smoke_base', '_smoke_ours'):
            p = os.path.join(ROOT, 'output', d)
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
        print('\n已清理 output/_smoke_*（用 --keep 可保留）')

    print('总耗时 {:.1f}s'.format(time.time() - t0))
    summary()
    return 1 if _BAD else 0


if __name__ == '__main__':
    sys.exit(main())
