# -*- coding: utf-8 -*-
"""12GB 机器开工前自检：一次性查完所有会让 STAGE 0 白跑的前置条件。

跑法（在 gaussian-splatting 目录下）：
    python ../src/preflight.py

设计原则：每项独立检查、失败不中断，最后汇总。这样一次就能看到
全部问题，不用改一个跑一次。
"""
import os
import sys
import glob

# Windows 控制台默认 GBK，直接 print 中文会乱码或抛 UnicodeEncodeError
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, 'gaussian-splatting')

_res = []


def chk(name, fn, fatal=True):
    try:
        ok, msg = fn()
    except Exception as e:
        ok, msg = False, f'{type(e).__name__}: {e}'
    _res.append((name, ok, msg, fatal))
    flag = 'OK  ' if ok else ('FAIL' if fatal else 'WARN')
    print(f'[{flag}] {name}: {msg}')


def c_py():
    v = '.'.join(map(str, sys.version_info[:3]))
    ok = sys.version_info[:2] == (3, 11)
    return ok, v + ('' if ok else ' | 必须 3.11（扩展按 cp311 ABI 绑定）')


def c_torch():
    import torch
    v, cu = torch.__version__, torch.version.cuda
    if not torch.cuda.is_available():
        return False, f'{v} 但 cuda 不可用'
    n = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    ok = v.startswith('2.4.1')
    return ok, (f'{v} cu{cu} | {n} {gb:.1f}GB sm_{cc[0]}{cc[1]}'
                + ('' if ok else ' (版本非 2.4.1)'))


def c_raster():
    try:
        from diff_gaussian_rasterization import (
            GaussianRasterizationSettings as S)
    except ImportError:
        return False, ('未安装。见 docs/STEP0_环境安装.md 第 4 步：'
                       'sm_86 走路线 A 拷二进制，其他架构走路线 B 编译')
    aa = 'antialiasing' in S._fields
    return aa, ('新版含 antialiasing' if aa else
                '装成旧版（_old）光栅化器，train.py 传 antialiasing 会报错')


def c_ext():
    miss = []
    for m in ('simple_knn._C', 'fused_ssim'):
        try:
            __import__(m)
        except ImportError:
            miss.append(m.split('.')[0])
    if miss:
        return False, f'缺 {", ".join(miss)}，见 STEP0 第 4 步'
    return True, 'simple_knn + fused_ssim 就绪'


def c_kernel():
    """扩展能 import 不代表 kernel 能跑：架构不符时只在启动 kernel 才崩。
    这里用 simple_knn 做一次最小的真实 CUDA 调用来提前暴露。"""
    import torch
    from simple_knn._C import distCUDA2
    pts = torch.rand(256, 3, device='cuda')
    d = distCUDA2(pts)
    torch.cuda.synchronize()
    return bool(torch.isfinite(d).all()), f'distCUDA2 跑通，{d.shape[0]} 点'


def c_deps():
    import cv2
    import numpy as np
    from plyfile import PlyData  # noqa: F401
    import scipy                 # noqa: F401
    lsd = hasattr(cv2, 'createLineSegmentDetector')
    return lsd, (f'cv2 {cv2.__version__} numpy {np.__version__}'
                 + ('' if lsd else ' | 缺 createLineSegmentDetector'))


def c_patch():
    p = os.path.join(REPO, 'scene', 'dataset_readers.py')
    s = open(p, encoding='utf-8').read()
    ok = 'EXPLICIT TEST SET' in s
    return ok, ('test.txt 补丁在位' if ok else
                '补丁丢失，八成是重新 clone 了，换回本机那份')


def c_truck():
    d = os.path.join(ROOT, 'data', 'tandt', 'truck')
    imgs = glob.glob(os.path.join(d, 'images', '*'))
    sp = os.path.join(d, 'sparse', '0', 'cameras.bin')
    if not os.path.exists(sp):
        return False, '缺 sparse/0/cameras.bin'
    return len(imgs) == 251, f'{len(imgs)} 帧 (应 251) + sparse OK'


def c_mask():
    from PIL import Image
    md = os.path.join(ROOT, 'results', 'masks', 'truck')
    ms = sorted(glob.glob(os.path.join(md, '*.png')))
    if not ms:
        return False, '掩膜目录为空，见 STEP1 文档第 7 步重新生成'
    im = os.path.join(ROOT, 'data', 'tandt', 'truck', 'images', '000001.jpg')
    a, b = Image.open(ms[0]).size, Image.open(im).size
    return len(ms) == 251 and a == b, f'{len(ms)} 个掩膜 {a} vs 原图 {b}'


def c_names():
    """掩膜按 basename 匹配，必须和 images 文件名一一对应"""
    md = os.path.join(ROOT, 'results', 'masks', 'truck')
    d = os.path.join(ROOT, 'data', 'tandt', 'truck', 'images')
    mi = {os.path.splitext(os.path.basename(p))[0]
          for p in glob.glob(os.path.join(md, '*.png'))}
    ii = {os.path.splitext(os.path.basename(p))[0]
          for p in glob.glob(os.path.join(d, '*'))}
    miss = ii - mi
    return not miss, ('文件名全部对应' if not miss
                      else f'{len(miss)} 帧无掩膜，如 {sorted(miss)[:3]}')


def c_evalres():
    """确认评测脚本已加 -r 参数（修正超分辨率评测的那处）"""
    s = open(os.path.join(HERE, 'eval_masked.py'), encoding='utf-8').read()
    ok = 'resolution=-1):' in s and 'args.resolution = resolution' in s
    return ok, ('eval_masked 支持 -r' if ok else
                'eval_masked 仍硬编码 resolution=-1，PSNR 会在超分下测')


def c_disk():
    import shutil
    gb = shutil.disk_usage(ROOT).free / 1024 ** 3
    # 7 个存盘点的 ply，truck 规模每个约 200-400MB
    return gb > 15, f'剩余 {gb:.1f} GB (7 个存盘点约需 3 GB)'


for n, f, fatal in [
    ('Python 版本', c_py, True),
    ('torch/CUDA', c_torch, True),
    ('光栅化器版本', c_raster, True),
    ('CUDA 扩展', c_ext, True),
    ('CUDA kernel 实跑', c_kernel, True),
    ('Python 依赖', c_deps, True),
    ('test.txt 补丁', c_patch, True),
    ('truck 数据', c_truck, True),
    ('truck 掩膜', c_mask, True),
    ('掩膜名对应', c_names, True),
    ('评测 -r 修正', c_evalres, True),
    ('磁盘空间', c_disk, False),
]:
    chk(n, f, fatal)

bad = [r for r in _res if not r[1] and r[3]]
warn = [r for r in _res if not r[1] and not r[3]]
print('\n' + '=' * 52)
if bad:
    print(f'{len(bad)} 项致命失败，先修完再跑 STAGE 0：')
    for n, _, m, _ in bad:
        print(f'  - {n}: {m}')
    sys.exit(1)
print('全部通过' + (f'（{len(warn)} 项警告）' if warn else '') + '，可以跑 STAGE 0')
