# -*- coding: utf-8 -*-
"""COLMAP 失败定位：分清是特征、匹配，还是 mapper 碎成多模型。

背景：plant_F_pm 和 zither_M_am 都只注册了 2 帧（162 / 148 输入），
两个场景同一个数，说明是流水线的系统性故障而不是场景不行。
下游的训练崩溃（_RasterizeGaussiansBackward 期望 [0,16,3]，高斯数归零）
只是 2 帧重建点云太少、被致密化剪光的结果，病根在这里。

三种可能，这个脚本分得开：
  1 特征没提出来 —— keypoints 行数接近 0。图太暗/太糊/纯色。
  2 匹配没建立   —— two_view_geometries 里有效对数接近 0。视差不足或重叠不够。
  3 mapper 碎了  —— distorted/sparse/ 下有多个模型，大的在 1 号或 2 号，
                    而 run_colmap.py 写死取 0 号。这是我脚本的 bug。

只读 database.db（SQLite，纯 python）和 images.bin 头 8 字节，
不调用 colmap 可执行文件，几秒出结果。
"""
import argparse
import os
import sqlite3
import struct
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)


def n_reg_in_bin(path):
    """images.bin 开头 8 字节是 uint64 的注册图像数。

    不用完整解析器：这里只要个数，读头部最省事也最不容易出错。
    """
    try:
        with open(path, 'rb') as f:
            return struct.unpack('<Q', f.read(8))[0]
    except Exception as e:
        return '读取失败 %s' % e


def hr(t):
    print('\n' + '=' * 66)
    print(t)
    print('=' * 66)


def check_db(db):
    """读 database.db：图像数、特征点数、匹配对数。"""
    hr('1/2 database.db（特征与匹配）')
    if not os.path.isfile(db):
        print('%s 不存在 -> feature_extractor 都没跑成。' % db)
        return
    print('%s  %.1f MB' % (db, os.path.getsize(db) / 1e6))
    con = sqlite3.connect(db)
    cur = con.cursor()

    def one(sql, d=None):
        try:
            r = cur.execute(sql).fetchone()
            return r[0] if r else d
        except Exception as e:
            return '查询失败 %s' % e

    n_img = one('SELECT COUNT(*) FROM images')
    print('images 表        %s 张' % n_img)

    # keypoints 表每行一张图，rows 字段是该图的特征点数
    n_kp_rows = one('SELECT COUNT(*) FROM keypoints')
    print('keypoints 表     %s 张图有记录' % n_kp_rows)
    try:
        kp = [r[0] for r in cur.execute('SELECT rows FROM keypoints')]
        if kp:
            kp.sort()
            print('  每图特征点数    中位 %d  最少 %d  最多 %d'
                  % (kp[len(kp) // 2], kp[0], kp[-1]))
            zero = sum(1 for v in kp if v < 100)
            print('  少于 100 点的图 %d / %d' % (zero, len(kp)))
            if kp[len(kp) // 2] < 500:
                print('  特征点偏少（中位 <500）。图可能太暗、太糊或纹理不足。')
    except Exception as e:
        print('  读 keypoints 失败: %s' % e)

    # 匹配：matches 是原始匹配，two_view_geometries 是过了几何校验的
    for tab in ('matches', 'two_view_geometries'):
        n_all = one('SELECT COUNT(*) FROM %s' % tab)
        n_ok = one('SELECT COUNT(*) FROM %s WHERE rows > 0' % tab)
        print('%-20s %s 条记录，其中有效(rows>0) %s' % (tab, n_all, n_ok))

    try:
        r = cur.execute(
            'SELECT rows FROM two_view_geometries WHERE rows > 0').fetchall()
        v = sorted(x[0] for x in r)
        if v:
            print('  有效图对的内点数 中位 %d  最少 %d  最多 %d'
                  % (v[len(v) // 2], v[0], v[-1]))
            # mapper 默认要 15 个内点才认这对，低于此的对等于不存在
            print('  内点 >=15 的图对 %d 对（mapper 的默认门槛）'
                  % sum(1 for x in v if x >= 15))
            if n_img and len(v) < n_img:
                print('  有效图对(%d) 少于图像数(%s)：图之间连不成链，'
                      'mapper 必然碎成多个小模型。' % (len(v), n_img))
        else:
            print('  没有任何有效图对 -> 匹配这步就失败了，不是 mapper 的问题。')
    except Exception as e:
        print('  读 two_view_geometries 失败: %s' % e)
    con.close()


def check_models(scene):
    """mapper 产出的所有模型，按注册帧数排序。

    run_colmap.py 写死取 sparse/0，但 mapper 在场景难的时候会输出
    sparse/0、sparse/1、sparse/2…… 每个是一个独立连通子重建，
    编号不代表大小。如果 0 号恰好是退化的小模型，后面全建在它上面，
    注册率也是按它算的 —— 那个 1.2% 可能根本不是真实情况。
    """
    hr('2/2 mapper 产出的模型（关键）')
    best = None
    for tag, d in (('distorted/sparse', os.path.join(scene, 'distorted',
                                                     'sparse')),
                   ('sparse', os.path.join(scene, 'sparse'))):
        print('\n[%s]' % tag)
        if not os.path.isdir(d):
            print('  不存在')
            continue
        subs = sorted(x for x in os.listdir(d)
                      if os.path.isdir(os.path.join(d, x)))
        if not subs:
            # 去畸变后的 sparse/ 可能是平铺的 bin 文件
            if any(f.endswith('.bin') for f in os.listdir(d)):
                n = n_reg_in_bin(os.path.join(d, 'images.bin'))
                print('  （平铺）注册 %s 帧' % n)
            else:
                print('  空目录 -> mapper 没产出任何模型')
            continue
        for s in subs:
            ib = os.path.join(d, s, 'images.bin')
            if not os.path.isfile(ib):
                print('  %-4s 缺 images.bin' % s)
                continue
            n = n_reg_in_bin(ib)
            print('  %-4s 注册 %s 帧' % (s, n))
            if tag == 'distorted/sparse' and isinstance(n, int):
                if best is None or n > best[1]:
                    best = (s, n)
    if best and best[0] != '0':
        print('\n最大的模型是 %s 号（%d 帧），不是 0 号。'
              % (best[0], best[1]))
        print('run_colmap.py 写死取 sparse/0，这就是注册率假低的原因。')
        print('-> 用 --model %s 重跑去畸变那一步即可，不必重跑匹配。'
              % best[0])
    elif best:
        print('\n最大的模型就是 0 号（%d 帧）。' % best[1])
        print('说明不是取错模型，是匹配/特征本身不行，看上面第 1 段。')
    return best


def main():
    ap = argparse.ArgumentParser(description='COLMAP 失败定位')
    ap.add_argument('-s', '--source', required=True,
                    help='场景目录，如 data/selfcap/plant_F_pm')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    name = os.path.basename(args.source.rstrip('/\\')) or 'scene'
    out = args.out or os.path.join(_ROOT, 'results',
                                   'colmapdiag_%s.txt' % name)
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    from selfcap_diag import Tee
    tee = Tee(out)
    sys.stdout = tee
    try:
        print('COLMAP 诊断   场景:', args.source)
        if not os.path.isdir(args.source):
            print('场景目录不存在')
        else:
            for sub in ('input', 'images'):
                d = os.path.join(args.source, sub)
                n = len([f for f in os.listdir(d)
                         for e in ['.jpg', '.png', '.jpeg']
                         if f.lower().endswith(e)]) \
                    if os.path.isdir(d) else -1
                print('%-8s %s' % (sub, '%d 张' % n if n >= 0 else '不存在'))
            check_db(os.path.join(args.source, 'distorted', 'database.db'))
            check_models(args.source)
        print('\n诊断结束。')
    finally:
        sys.stdout = tee.stdout
        tee.close()
    print('\n报告已写入 ->', out)


if __name__ == '__main__':
    main()
