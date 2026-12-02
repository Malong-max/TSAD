# -*- coding: utf-8 -*-
"""把已编译好的三个 CUDA 扩展打包 / 安装到另一台机器，跳过编译。

背景：3DGS 的三个扩展（diff_gaussian_rasterization / simple_knn /
fused_ssim）编译时 setup.py 不指定 -gencode，torch 会按**当前 GPU 架构**
编译，且不生成 PTX。所以二进制只能在同架构（同 compute capability）
+ 同 Python ABI + 同 torch 版本 的机器上复用。

本机编译产物：cp311-win_amd64 / sm_86 / torch 2.4.1+cu121。

打包（在已装好扩展的机器上）：
    python pack_ext.py
    python pack_ext.py -o D:\\some\\where.zip

安装（在目标机器上，已 conda activate gs）：
    python pack_ext.py --install D:\\happy\\3DGS\\gs_ext_cp311_sm86.zip

安装前会校验 Python ABI / GPU 架构 / torch 版本，任一不符就拒绝，
避免装出一个能 import 但 kernel 启动即崩的环境。
"""
import os
import sys
import json
import shutil
import zipfile
import argparse
import sysconfig

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# 包名 -> (site-packages 下需要打包的相对路径, 是否必须存在)
# fused_ssim 的 .pyd 直接躺在 site-packages 根下，不在包目录里
TARGETS = [
    ('diff_gaussian_rasterization', ['diff_gaussian_rasterization'], True),
    ('simple_knn', ['simple_knn'], True),
    ('fused_ssim', ['fused_ssim'], True),
]
LOOSE_GLOB = 'fused_ssim_cuda*.pyd'   # site-packages 根下的散装 pyd


def sp_dir():
    return sysconfig.get_paths()['purelib']


def abi_tag():
    """cp311 这样的标签，扩展 .pyd 文件名里带的就是它"""
    return f'cp{sys.version_info.major}{sys.version_info.minor}'


def gpu_arch():
    """返回 sm_86 形式的架构串，没有 GPU 返回 None"""
    try:
        import torch
        if not torch.cuda.is_available():
            return None, None
        cc = torch.cuda.get_device_capability(0)
        return f'sm_{cc[0]}{cc[1]}', torch.cuda.get_device_name(0)
    except Exception:
        return None, None


def torch_ver():
    try:
        import torch
        return torch.__version__
    except Exception:
        return None


def env_fingerprint():
    arch, name = gpu_arch()
    return {
        'python': '.'.join(map(str, sys.version_info[:3])),
        'abi': abi_tag(),
        'torch': torch_ver(),
        'gpu_arch': arch,
        'gpu_name': name,
        'platform': sysconfig.get_platform(),
    }


def collect(sp):
    """列出要打包的 (绝对路径, zip 内相对路径)"""
    import glob
    items = []
    for pkg, paths, must in TARGETS:
        for rel in paths:
            src = os.path.join(sp, rel)
            if not os.path.isdir(src):
                if must:
                    raise SystemExit(f'缺 {rel}，本机 {pkg} 没装好？')
                continue
            for root, _, files in os.walk(src):
                if '__pycache__' in root:
                    continue
                for f in files:
                    p = os.path.join(root, f)
                    items.append((p, os.path.relpath(p, sp).replace('\\', '/')))
    # dist-info 一起带上，否则 pip list 看不到、也无法 uninstall
    for d in glob.glob(os.path.join(sp, '*.dist-info')):
        base = os.path.basename(d).lower()
        if not any(k in base for k in
                   ('gaussian_rasterization', 'simple_knn', 'fused_ssim')):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                p = os.path.join(root, f)
                items.append((p, os.path.relpath(p, sp).replace('\\', '/')))
    # site-packages 根下的散装 pyd
    for p in glob.glob(os.path.join(sp, LOOSE_GLOB)):
        items.append((p, os.path.basename(p)))
    return items


def do_pack(out):
    sp = sp_dir()
    fp = env_fingerprint()
    if fp['gpu_arch'] is None:
        print('警告：本机检测不到 GPU，无法确认二进制架构，仍继续打包')
    items = collect(sp)
    if not items:
        raise SystemExit('没收集到任何文件')

    os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('_fingerprint.json',
                   json.dumps(fp, ensure_ascii=False, indent=2))
        for src, rel in items:
            z.write(src, 'sp/' + rel)

    mb = os.path.getsize(out) / 1024 ** 2
    print(f'打包 {len(items)} 个文件 -> {out}  ({mb:.2f} MB)')
    print('环境指纹：')
    for k, v in fp.items():
        print(f'  {k:<10} {v}')
    print('\n目标机器必须 abi / gpu_arch / torch 三项全部相同才能用。')
    print('不同则改走 docs/STEP0_环境安装.md 的路线 B（本地编译）。')


def do_install(zpath, force=False):
    if not os.path.exists(zpath):
        raise SystemExit(f'找不到 {zpath}')
    with zipfile.ZipFile(zpath) as z:
        src_fp = json.loads(z.read('_fingerprint.json'))
        names = [n for n in z.namelist() if n.startswith('sp/')]

        cur = env_fingerprint()
        print('源环境 vs 当前环境：')
        bad = []
        for k in ('abi', 'gpu_arch', 'torch'):
            a, b = src_fp.get(k), cur.get(k)
            same = (a == b)
            print(f'  {k:<10} {a}  ->  {b}   {"OK" if same else "不一致"}')
            if not same:
                bad.append(k)
        print(f'  {"gpu_name":<10} {src_fp.get("gpu_name")}  ->  '
              f'{cur.get("gpu_name")}')

        if bad and not force:
            print()
            if 'gpu_arch' in bad:
                print('GPU 架构不同。二进制只含源机架构的 cubin、无 PTX，'
                      '装上去 import 能过但 kernel 一启动就报\n'
                      '  no kernel image is available for execution on the device')
            if 'abi' in bad:
                print('Python ABI 不同，.pyd 根本无法加载。'
                      'gs 环境必须是 Python 3.11。')
            if 'torch' in bad:
                print('torch 版本不同，C++ ABI 不保证兼容，'
                      '必须是 2.4.1+cu121。')
            print('\n拒绝安装。请改走 docs/STEP0_环境安装.md 的路线 B '
                  '（本地编译），或确认无误后加 --force。')
            sys.exit(1)

        sp = sp_dir()
        print(f'\n解到 {sp}')
        n = 0
        for nm in names:
            rel = nm[3:]
            if not rel:
                continue
            dst = os.path.join(sp, rel.replace('/', os.sep))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(nm) as f, open(dst, 'wb') as o:
                shutil.copyfileobj(f, o)
            n += 1
    print(f'写入 {n} 个文件')

    print('\n验证 import：')
    ok = True
    try:
        from diff_gaussian_rasterization import GaussianRasterizationSettings as S
        aa = 'antialiasing' in S._fields
        print(f'  diff_gaussian_rasterization OK, antialiasing={aa}')
        ok &= aa
    except Exception as e:
        print(f'  diff_gaussian_rasterization FAIL: {e}')
        ok = False
    for m in ('simple_knn._C', 'fused_ssim'):
        try:
            __import__(m)
            print(f'  {m} OK')
        except Exception as e:
            print(f'  {m} FAIL: {e}')
            ok = False

    print('\n' + ('import 全通过。' if ok else 'import 有失败项。'))
    print('注意：import 成功不代表 kernel 能跑。必须再做一次真实冒烟：')
    print('  cd /d D:\\happy\\3DGS\\gaussian-splatting')
    print('  python train.py -s ../data/tandt/truck -m ../output/smoke '
          '--eval -r 1 --iterations 300 --save_iterations 300 '
          '--test_iterations 300')
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(
        description='打包 / 安装已编译的 3DGS CUDA 扩展')
    ap.add_argument('--install', metavar='ZIP', default=None,
                    help='安装模式：指定 zip 路径')
    ap.add_argument('-o', '--out', default=None, help='打包输出路径')
    ap.add_argument('--force', action='store_true',
                    help='指纹不符也强行安装（不建议）')
    args = ap.parse_args()

    if args.install:
        do_install(args.install, args.force)
    else:
        fp = env_fingerprint()
        out = args.out or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            f'gs_ext_{fp["abi"]}_{fp["gpu_arch"] or "unknown"}.zip')
        do_pack(out)


if __name__ == '__main__':
    main()
