# -*- coding: utf-8 -*-
"""批量生成细长结构掩膜

对 prepared/{scene}/full/images/ 下的所有图片生成细长结构掩膜，保存到
results/masks/{short_name}/。

## 命名约定（重要）

prepared/ 下的场景名带数据集前缀（m360_bicycle、tandt_truck），而
results/masks/ 下已有的掩膜用短名（bicycle、truck）。本脚本默认剥掉前缀
以沿用既有约定，否则同一场景会出现两份掩膜目录，评测时容易对错。

## 用法（在项目根目录执行）

# 论文主实验的 5 个场景
python src/batch_masks.py --scenes m360_bicycle m360_garden m360_kitchen ^
    tandt_truck m360_room

# 全部 prepared 场景
python src/batch_masks.py

# 已有掩膜的场景强制重新生成
python src/batch_masks.py --force

# 掩膜太宽/太窄时调这个参数
python src/batch_masks.py --scenes m360_garden --max-width 6

## 生成后必须做的质量抽查

打开 results/masks/{scene}/ 下若干张 png，确认框住的是栏杆、辐条、电线
这类细长结构，而不是树叶纹理或草地。掩膜错了，后面所有分区指标都是垃圾
数据 —— 这是本方向最容易翻车且最难事后发现的一环。脚本会打印面积占比并
对异常值告警，但目视检查不可省略。
"""
import os
import sys
import json
import argparse

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, 'gaussian-splatting')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import thin_struct

PREFIXES = ('m360_', 'tandt_', 'db_', 'video_')


def short_name(scene, keep_prefix=False):
    """m360_bicycle -> bicycle（沿用 results/masks 既有约定）"""
    if keep_prefix:
        return scene
    for p in PREFIXES:
        if scene.startswith(p):
            return scene[len(p):]
    return scene


def _first_image_size(d):
    """返回目录下第一张图的 (h,w)，用于分辨率一致性校验。取不到返回 None。"""
    if not os.path.isdir(d):
        return None
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        img = cv2.imread(os.path.join(d, f))
        if img is not None:
            return (int(img.shape[0]), int(img.shape[1]))
    return None


_img_size = _first_image_size


def _mask_size(d):
    """返回目录下第一张掩膜的 (h,w)。掩膜是单通道 png。"""
    if not os.path.isdir(d):
        return None
    for f in sorted(os.listdir(d)):
        if not f.endswith('.png'):
            continue
        m = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            return (int(m.shape[0]), int(m.shape[1]))
    return None


def _mask_mean_ratio(d, sample=20):
    """采样估算已有掩膜的平均面积占比。

    断点续跑跳过时不会重新计算 ratio，若不补这一步，汇总表会显示
    0.000%，看起来像掩膜是空的 —— 实际 bicycle 约 0.67%、truck 约 2.6%。
    细长结构本身占比就低，这个数量级是正常的。
    """
    if not os.path.isdir(d):
        return None
    fs = [f for f in sorted(os.listdir(d)) if f.endswith('.png')]
    if not fs:
        return None
    step = max(1, len(fs) // sample)
    vals = []
    for f in fs[::step][:sample]:
        m = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        vals.append(float((m > 127).sum()) / m.size)
    return sum(vals) / len(vals) if vals else None


# 官方 full_eval.py 的分辨率协议：掩膜必须与训练/渲染所用分辨率一致，
# 否则 eval_masked 会把掩膜 resize 到渲染尺寸，细长结构被插值糊掉，
# 局部指标的区分度随之下降。
#   Mip-NeRF360 室外 -> images_4
#   Mip-NeRF360 室内 -> images_2
#   Tanks & Temples  -> images（原图）
OFFICIAL_IMAGES = {
    'm360_bicycle': 'images_4', 'm360_garden': 'images_4',
    'm360_stump': 'images_4', 'm360_flowers': 'images_4',
    'm360_treehill': 'images_4',
    'm360_kitchen': 'images_2', 'm360_room': 'images_2',
    'm360_counter': 'images_2', 'm360_bonsai': 'images_2',
    'tandt_truck': 'images', 'tandt_train': 'images',
    'db_drjohnson': 'images', 'db_playroom': 'images',
}

# prepared 场景名 -> data/ 下的原始路径
DATA_PATH = {
    'm360_bicycle': 'data/m360/bicycle', 'm360_garden': 'data/m360/garden',
    'm360_kitchen': 'data/m360/kitchen', 'm360_room': 'data/m360/room',
    'm360_counter': 'data/m360/counter', 'm360_bonsai': 'data/m360/bonsai',
    'm360_stump': 'data/m360/stump',
    'tandt_truck': 'data/tandt/truck', 'tandt_train': 'data/tandt/train',
    'db_drjohnson': 'data/db/drjohnson', 'db_playroom': 'data/db/playroom',
}


def resolve_source(scene, prepared_dir, use_data):
    """决定从哪个目录取图片生成掩膜。

    use_data=True 时按官方分辨率协议从 data/ 取，掩膜尺寸与训练一致；
    否则回退到 prepared/{scene}/full/images（res=4，仅室外场景恰好匹配）。
    """
    if use_data and scene in DATA_PATH:
        sub = OFFICIAL_IMAGES.get(scene, 'images')
        d = os.path.join(ROOT, DATA_PATH[scene], sub)
        if os.path.isdir(d):
            return d, '{}:{}'.format(DATA_PATH[scene], sub)
        print('    [提示] {} 不存在，回退到 prepared/'.format(
            DATA_PATH[scene] + '/' + sub))
    d = os.path.join(prepared_dir, scene, 'full', 'images')
    return d, '{}:full/images'.format(scene)


def find_prepared_scenes(prepared_dir):
    """扫描 prepared/ 目录，返回所有含 full/images/ 的场景名"""
    scenes = []
    if not os.path.isdir(prepared_dir):
        return scenes
    for name in sorted(os.listdir(prepared_dir)):
        if os.path.isdir(os.path.join(prepared_dir, name, 'full', 'images')):
            scenes.append(name)
    return scenes


def main():
    ap = argparse.ArgumentParser(description='批量生成细长结构掩膜')
    ap.add_argument('--scenes', nargs='*', default=None,
                    help='指定场景名（prepared/ 下的目录名，如 m360_bicycle），'
                         '默认全部')
    ap.add_argument('--prepared-dir', default='prepared')
    ap.add_argument('--out-dir', default='results/masks')
    ap.add_argument('--from-data', action='store_true',
                    help='按官方分辨率协议从 data/ 取图生成掩膜（推荐）。'
                         '室外用 images_4、室内用 images_2、T&T 用 images，'
                         '保证掩膜尺寸与训练/渲染一致，避免 resize 变糊')
    ap.add_argument('--keep-prefix', action='store_true',
                    help='输出目录保留 m360_/tandt_ 前缀')
    ap.add_argument('--max-side', type=float, default=None,
                    help='图片最长边缩放（像素），None 不缩放')
    ap.add_argument('--max-width', type=int, default=4,
                    help='细长结构最大宽度（像素，默认 4）')
    ap.add_argument('--min-len-ratio', type=float, default=0.04,
                    help='LSD 最短线段占对角线比例（默认 0.04）')
    ap.add_argument('--force', action='store_true',
                    help='已存在掩膜时强制重新生成')
    args = ap.parse_args()

    prepared_dir = os.path.join(ROOT, args.prepared_dir)
    scenes = args.scenes or find_prepared_scenes(prepared_dir)
    if not scenes:
        print('未找到任何场景，请检查 {}'.format(prepared_dir))
        return 1

    print('共 {} 个场景: {}'.format(len(scenes), ', '.join(scenes)))
    print('图片来源: {}'.format(
        'data/ 按官方分辨率协议' if args.from_data
        else 'prepared/*/full/images（res=4）'))
    print('掩膜参数: max_width={} min_len_ratio={} max_side={}'.format(
        args.max_width, args.min_len_ratio, args.max_side))
    if not args.from_data:
        print('提示: 室内场景官方用 images_2，与 prepared 的 res=4 不一致。'
              '\n      做主线实验建议加 --from-data 以保证掩膜分辨率对齐。')
    print()

    summary = {}
    total_images = 0

    for scene in scenes:
        img_dir, src_tag = resolve_source(scene, prepared_dir, args.from_data)
        if not os.path.isdir(img_dir):
            print('  [跳过] {}: images 目录不存在 ({})'.format(scene, img_dir))
            continue

        sname = short_name(scene, args.keep_prefix)
        out_dir = os.path.join(ROOT, args.out_dir, sname)

        n_src = len([f for f in os.listdir(img_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        n_exist = (len([f for f in os.listdir(out_dir)
                        if f.endswith('.png')])
                   if os.path.isdir(out_dir) else 0)

        # 断点续跑：已有足量掩膜**且分辨率匹配**才跳过。
        # 只比数量是不够的 —— 若旧掩膜是在 prepared 的 res=4 下生成，
        # 而本次要按官方 images_2 重新生成，数量相同但尺寸不同，
        # 评测时会被 resize 糊掉，局部指标区分度随之下降。
        if n_exist >= n_src and n_exist > 0 and not args.force:
            src_size = _img_size(img_dir)
            msk_size = _mask_size(out_dir)
            if src_size and msk_size and src_size != msk_size:
                print('  [分辨率不符] {}: 掩膜 {} != 图片 {}，需重新生成'
                      .format(scene, msk_size, src_size))
            else:
                exist_ratio = _mask_mean_ratio(out_dir)
                print('  [已存在] {} -> {} ({} 张, {}, 占比 {:.3%}，'
                      '用 --force 重新生成)'.format(
                          scene, sname, n_exist, src_size or '?',
                          exist_ratio if exist_ratio is not None else 0.0))
                summary[sname] = {'n_images': n_exist, 'skipped': True,
                                  'source': scene, 'img_source': src_tag,
                                  'size': src_size,
                                  'mean_ratio': exist_ratio}
                total_images += n_exist
                continue

        print('  [{}] {} 张图 ({}) -> {}'.format(
            scene, n_src, src_tag, out_dir))
        os.makedirs(out_dir, exist_ok=True)

        ratios = thin_struct.build_masks(
            img_dir, out_dir,
            max_side=args.max_side,
            max_width=args.max_width,
            min_len_ratio=args.min_len_ratio)

        if not ratios:
            print('    警告: 未生成任何掩膜')
            summary[sname] = {'n_images': 0, 'source': scene}
            continue

        vals = list(ratios.values())
        mean_r = sum(vals) / len(vals)
        print('    {} 张掩膜, 面积占比 {:.3%} (min {:.3%} / max {:.3%})'
              .format(len(vals), mean_r, min(vals), max(vals)))

        # 占比异常告警：这两种情况都会让分区指标失去意义
        if mean_r > 0.25:
            print('    警告: 占比 >25%，可能把普通纹理也框进来了。'
                  '掩膜内指标会被大量非细长像素稀释，建议调小 --max-width')
        elif mean_r < 0.002:
            print('    警告: 占比 <0.2%，细长结构可能没被检出。'
                  'patch 采样会取不到足够样本，建议调大 --max-width')

        summary[sname] = {
            'n_images': len(vals),
            'mean_ratio': mean_r,
            'min_ratio': min(vals),
            'max_ratio': max(vals),
            'source': scene,
            'out_dir': out_dir,
        }
        total_images += len(vals)

    print()
    print('=' * 60)
    print('完成: {} 个场景, {} 张掩膜'.format(len(summary), total_images))
    print()
    print('{:<16} {:>7} {:>11} {:>9}'.format(
        '场景', '图片数', '平均占比', '状态'))
    print('-' * 60)
    for sname, info in summary.items():
        print('{:<16} {:>7} {:>10} {:>9}'.format(
            sname, info.get('n_images', 0),
            '{:.3%}'.format(info.get('mean_ratio', 0.0)),
            '已存在' if info.get('skipped') else '新生成'))

    out_json = os.path.join(ROOT, args.out_dir, 'summary.json')
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n汇总已保存: {}'.format(out_json))

    # 抽查提醒：这一步不能省
    print('\n下一步：目视抽查 results/masks/ 下的掩膜 png，确认框住的是'
          '\n栏杆/辐条/电线这类细长结构而非树叶纹理，再开始训练。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
