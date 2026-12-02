# -*- coding: utf-8 -*-
"""对 <scene>/input/ 跑 COLMAP，产出 3DGS 需要的 images/ + sparse/0/。

不用官方 convert.py 的原因：它靠 ImageMagick 做 resize（我们不需要），
而且不报告**注册率** —— COLMAP 经常只注册一部分帧就收工，这个数不看到
就等于不知道位姿质量，后面所有指标都建在沙子上。

匹配器用 exhaustive：我们是同一时段多段视频合并，帧序不连续，
sequential_matcher 会漏掉段与段之间的匹配。130 帧是 8385 对，能接受。

用法：
  python src/run_colmap.py -s data/selfcap/zither_M_am
  python src/run_colmap.py -s data/selfcap/plant_F_pm --camera SIMPLE_RADIAL
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys


def need_colmap(name):
    """确认 colmap 可调用。

    subprocess 找不到程序时抛 FileNotFoundError: [WinError 2]，堆栈里
    只有 CreateProcess，看不出缺的是哪个程序 —— 提前拦住并给出装法。
    """
    p = shutil.which(name)
    if p:
        return p
    sys.exit(
        '找不到 colmap。装法：\n'
        '  1) https://github.com/colmap/colmap/releases 下 Windows 预编译包\n'
        '     （文件名形如 colmap-x.x-windows-cuda.zip）\n'
        '  2) 解压，把里面的 bin 目录加进 PATH\n'
        '  3) 新开一个 cmd，确认 colmap -h 有输出\n'
        '或者不改 PATH，直接指路径：'
        r'--colmap D:\COLMAP\bin\colmap.exe')


def n_reg_in_bin(path):
    """images.bin 开头 8 字节是 uint64 的注册图像数。"""
    try:
        with open(path, 'rb') as f:
            return struct.unpack('<Q', f.read(8))[0]
    except Exception:
        return None


def pick_model(sparse_dir, want=None):
    """选 mapper 产出的模型。

    以前这里写死 sparse/0，是个 bug：mapper 在场景难的时候会输出
    sparse/0、sparse/1、sparse/2…… 每个是一个独立连通子重建，**编号不代表
    大小**。0 号若是退化的小模型，后面去畸变、训练、指标全建在它上面，
    而打印的注册率也是按它算的，看起来像"场景不行"，实则取错了模型。
    默认改成按注册帧数取最大的那个。
    """
    if not os.path.isdir(sparse_dir):
        sys.exit('重建失败：没有 %s。常见原因是纹理不足或视差不够' % sparse_dir)
    subs = sorted(x for x in os.listdir(sparse_dir)
                  if os.path.isdir(os.path.join(sparse_dir, x)))
    if not subs:
        sys.exit('重建失败：%s 下没有模型子目录' % sparse_dir)
    if want is not None:
        p = os.path.join(sparse_dir, want)
        if not os.path.isdir(p):
            sys.exit('指定的模型 %s 不存在，现有: %s' % (want, subs))
        print('按 --model 指定取 sparse/%s' % want)
        return p
    stat = []
    for s in subs:
        n = n_reg_in_bin(os.path.join(sparse_dir, s, 'images.bin'))
        stat.append((s, n if isinstance(n, int) else -1))
    for s, n in stat:
        print('  sparse/%-4s 注册 %s 帧' % (s, n if n >= 0 else '?'))
    best = max(stat, key=lambda x: x[1])
    if len(stat) > 1:
        print('mapper 产出 %d 个模型，取最大的 sparse/%s（%d 帧）。'
              % (len(stat), best[0], best[1]))
        print('多模型说明图像连不成一条链，即便取了最大的也只覆盖部分视角。')
    return os.path.join(sparse_dir, best[0])


def run(cmd, step):
    print('\n[%s] %s' % (step, ' '.join(cmd[:3]) + ' ...'), flush=True)
    p = subprocess.run(cmd)
    if p.returncode != 0:
        sys.exit('[%s] COLMAP 返回 %d，停止' % (step, p.returncode))


def count_images(sparse_dir, colmap):
    """从 sparse 模型里数注册了多少张图。用 model_analyzer 的输出。"""
    try:
        p = subprocess.run([colmap, 'model_analyzer', '--path', sparse_dir],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        txt = p.stdout.decode('utf-8', 'ignore')
    except Exception:
        return None, ''
    # 注册数以 images.bin 头部的 uint64 为准，不解析 model_analyzer 文本。
    # 实测它给出过 6（真实是 162），而且同一次运行里 Points / Mean track
    # length 那几行也没出现，说明输出格式跟预期不符（COLMAP 3.9.1 + .BAT
    # 包装）。文本解析在这里没有必要冒风险，bin 头部是权威的。
    n = n_reg_in_bin(os.path.join(sparse_dir, 'images.bin'))
    return n, txt


def main():
    ap = argparse.ArgumentParser(description='对 input/ 跑 COLMAP 稀疏重建')
    ap.add_argument('-s', '--source', required=True, help='含 input/ 的场景目录')
    ap.add_argument('--colmap', default='colmap', help='colmap 可执行文件')
    ap.add_argument('--camera', default='OPENCV',
                    help='相机模型。手机视频用 OPENCV；畸变小可试 SIMPLE_RADIAL')
    ap.add_argument('--no_gpu', action='store_true', help='CPU 跑特征提取')
    ap.add_argument('--model', default=None,
                    help='指定用 distorted/sparse 下的哪个模型（如 1）。'
                         '默认取注册帧数最多的')
    ap.add_argument('--skip_sfm', action='store_true',
                    help='跳过特征/匹配/mapper，只重做去畸变。'
                         '换 --model 重来时用，省几十分钟')
    ap.add_argument('--out', default=None,
                    help='日志落盘路径，默认 results/colmap_<场景名>.txt')
    args = ap.parse_args()

    # 注册率必须落盘。上一轮它只打了屏，窗口一关就丢了，
    # 而位姿质量不明的话后面所有指标都建在沙子上。
    _name = os.path.basename(args.source.rstrip('/\\')) or 'scene'
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _out = args.out or os.path.join(_root, 'results',
                                    'colmap_%s.txt' % _name)
    if os.path.dirname(_out):
        os.makedirs(os.path.dirname(_out), exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from selfcap_diag import Tee
    import atexit
    _tee = Tee(_out)
    sys.stdout = _tee

    def _fin():
        sys.stdout = _tee.stdout
        _tee.close()
        print('\nCOLMAP 日志已写入 ->', _out)
    atexit.register(_fin)

    colmap = need_colmap(args.colmap)
    print('colmap: %s' % colmap)
    args.colmap = colmap

    src = os.path.abspath(args.source)
    img_in = os.path.join(src, 'input')
    if not os.path.isdir(img_in):
        sys.exit('没有 %s，先跑 extract_frames.py' % img_in)
    n_in = len([f for f in os.listdir(img_in)
                if f.lower().endswith(('.jpg', '.png'))])
    print('输入 %d 张图：%s' % (n_in, img_in))

    dist = os.path.join(src, 'distorted')
    os.makedirs(os.path.join(dist, 'sparse'), exist_ok=True)
    db = os.path.join(dist, 'database.db')
    gpu = '0' if args.no_gpu else '1'

    if args.skip_sfm:
        print('--skip_sfm：沿用已有的 database.db 和 distorted/sparse')
    else:
        run([args.colmap, 'feature_extractor', '--database_path', db,
             '--image_path', img_in, '--ImageReader.single_camera', '1',
             '--ImageReader.camera_model', args.camera,
             '--SiftExtraction.use_gpu', gpu], '1/4 特征提取')

        run([args.colmap, 'exhaustive_matcher', '--database_path', db,
             '--SiftMatching.use_gpu', gpu], '2/4 特征匹配')

        run([args.colmap, 'mapper', '--database_path', db,
             '--image_path', img_in,
             '--output_path', os.path.join(dist, 'sparse'),
             '--Mapper.ba_global_function_tolerance', '0.000001'],
            '3/4 稀疏重建')

    m0 = pick_model(os.path.join(dist, 'sparse'), args.model)
    n_pick = n_reg_in_bin(os.path.join(m0, 'images.bin'))
    if isinstance(n_pick, int) and n_pick < 0.5 * n_in:
        print('警告：选中的模型只有 %d/%d 帧。重建碎了，'
              '后面的指标不可信。' % (n_pick, n_in))

    # 重跑时必须清掉上次的产物：sparse/ 里的旧 bin 会被下面的搬移逻辑
    # 混进 sparse/0，images/ 里的旧图会让帧数对不上模型
    for old in ('sparse', 'images', 'stereo', 'run-colmap-geometric.sh',
                'run-colmap-photometric.sh'):
        p = os.path.join(src, old)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.isfile(p):
            os.remove(p)

    run([args.colmap, 'image_undistorter', '--image_path', img_in,
         '--input_path', m0, '--output_path', src,
         '--output_type', 'COLMAP'], '4/4 去畸变')

    # image_undistorter 把模型写在 sparse/ 根下，3DGS 要 sparse/0/
    sp = os.path.join(src, 'sparse')
    s0 = os.path.join(sp, '0')
    os.makedirs(s0, exist_ok=True)
    for f in os.listdir(sp):
        if f != '0':
            shutil.move(os.path.join(sp, f), os.path.join(s0, f))

    n_reg, info = count_images(s0, args.colmap)
    n_out = len(os.listdir(os.path.join(src, 'images')))
    print('\n' + '=' * 62)
    print('注册 %s / %d 帧，去畸变后 images/ 有 %d 张'
          % (n_reg if n_reg is not None else '?', n_in, n_out))
    for k in ('Points', 'Mean track length', 'Mean observations',
              'Mean reprojection error'):
        for line in info.splitlines():
            if line.strip().startswith(k):
                print('  ' + line.strip())
    if n_reg is not None and n_reg < 0.8 * n_in:
        print('警告：注册率 %.0f%% 偏低，位姿质量可疑，后面的指标会不可信。'
              % (100.0 * n_reg / n_in))
    print('可以训练了：-s %s' % src)
    print('=' * 62)


if __name__ == '__main__':
    main()
