"""列出本机 src 代码指纹 + output 关键产物状态，用来决定要往 12GB 机器传什么。

两台机器各跑一次 `python src/sync_check.py`，对比输出即可：
  - 代码段：md5 不同 -> 该文件要传；对方缺 -> 要传
  - 产物段：只在 12GB 机器上有意义，用来确认 per_cam 到底齐不齐

只读，不写任何文件。
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()[:10]


def code_section():
    """方向 A 用到的文件。其它方向（thin_*/coverage 等）不列，减少噪声。"""
    names = [
        'pose_noise.py', 'pose_opt.py', 'pose_residual.py', 'render_pose.py',
        'pose_curve.py', 'train_pose.py', 'train_pose_opt.py',
        'test_pose_noise.py', 'test_pose_residual.py', 'test_pose_opt.py',
        'test_render_pose.py', 'test_bake.py',
        'run_pose_sweep.sh', 'run_step3_tail.sh', 'sync_check.py',
    ]
    print('=== 代码（md5 前10位 | 大小 | 修改时间）===')
    for n in names:
        p = os.path.join(HERE, n)
        if not os.path.exists(p):
            print('{:<26} 缺失'.format(n))
            continue
        st = os.stat(p)
        import time
        print('{:<26} {} {:>7}B {}'.format(
            n, md5(p), st.st_size,
            time.strftime('%m-%d %H:%M', time.localtime(st.st_mtime))))


def probe_json(path):
    """返回一行摘要。重点是 per_cam 有没有、有多少个相机。"""
    if not os.path.exists(path):
        return '缺失'
    try:
        j = json.load(open(path, encoding='utf-8'))
    except Exception as e:
        return '读不出: {}'.format(e)
    pc = j.get('per_cam')
    bits = []
    if pc is None:
        bits.append('无 per_cam')
    else:
        bits.append('per_cam={}'.format(len(pc)))
        k = sorted(pc)[0]
        bits.append('键样例={}'.format(k))
    for k in ('rot_deg_mean', 'scene_radius', 'n_perturbed'):
        if k in j:
            bits.append('{}={}'.format(k, j[k]))
    if 'PSNR' in str(j)[:200] or any('PSNR' in str(v) for v in j.values()
                                     if isinstance(v, dict)):
        for v in j.values():
            if isinstance(v, dict) and 'PSNR' in v:
                bits.append('PSNR={:.3f}'.format(v['PSNR']))
                break
    return ' | '.join(bits)


def output_section():
    out = os.path.join(ROOT, 'output')
    print('\n=== output 产物 ===')
    if not os.path.isdir(out):
        print('没有 output 目录')
        return
    for d in sorted(os.listdir(out)):
        dp = os.path.join(out, d)
        if not os.path.isdir(dp):
            continue
        # 只关心方向 A 的目录
        if not (d.startswith('pose_') or d.startswith('po_')
                or d.startswith('e3')):
            continue
        plys = []
        pcd = os.path.join(dp, 'point_cloud')
        if os.path.isdir(pcd):
            plys = [x for x in sorted(os.listdir(pcd))
                    if os.path.exists(os.path.join(pcd, x, 'point_cloud.ply'))]
        print('\n[{}]  存盘点: {}'.format(d, ','.join(plys) or '无'))
        for fn in ('results.json', 'pose_noise.json', 'pose_learned.json'):
            print('  {:<19} {}'.format(fn, probe_json(os.path.join(dp, fn))))


def results_section():
    print('\n=== results 汇总文件 ===')
    for n in ('pose_curve_truck.json', 'pose_residual_truck.json'):
        p = os.path.join(ROOT, 'results', n)
        print('{:<28} {}'.format(
            n, '存在 {}B'.format(os.path.getsize(p)) if os.path.exists(p)
            else '缺失'))


if __name__ == '__main__':
    print('机器路径: {}\n'.format(ROOT))
    code_section()
    output_section()
    results_section()
