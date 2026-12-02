"""汇总位姿噪声扫描结果，直接给出"前提是否成立"的判定。

判据在 run_pose_sweep.sh 里已经预注册：
  sigma_rot=0.5deg 档位相对 base 的 PSNR 跌幅 >= 1.5 dB 才算前提成立。
这里只负责如实报出来，不做任何事后调整。
"""
import os
import re
import json
import argparse

CRIT_SIGMA = 0.5      # 预注册的判据档位（度）
CRIT_DROP = 1.5       # 预注册的最小跌幅（dB）


def read_one(d):
    """读一个输出目录，返回 (指标 dict, 噪声统计 dict)"""
    rp = os.path.join(d, 'results.json')
    if not os.path.exists(rp):
        return None, None
    with open(rp, encoding='utf-8') as f:
        full = json.load(f)
    # {method: {SSIM,PSNR,LPIPS}}，取迭代数最大的那个 method
    if not full:
        return None, None
    key = sorted(full.keys())[-1]
    m = full[key]
    np_ = os.path.join(d, 'pose_noise.json')
    noise = None
    if os.path.exists(np_):
        with open(np_, encoding='utf-8') as f:
            noise = json.load(f)
    return dict(method=key, PSNR=m.get('PSNR'), SSIM=m.get('SSIM'),
                LPIPS=m.get('LPIPS')), noise


def collect(outputs, prefix):
    rows = []
    for name in sorted(os.listdir(outputs)):
        if not name.startswith(prefix):
            continue
        mo = re.match(re.escape(prefix) + r'([0-9.]+)$', name)
        if not mo:
            continue
        sigma = float(mo.group(1))
        met, noise = read_one(os.path.join(outputs, name))
        if met is None:
            print('[warn] 无 results.json，跳过 ' + name)
            continue
        r = dict(sigma_rot_deg=sigma, dirname=name, **met)
        if noise:
            r['rot_err_mean'] = noise['rot_err_deg']['mean']
            r['trans_err_ratio_mean'] = noise.get(
                'trans_err_ratio', {}).get('mean', 0.0)
            r['n_perturbed'] = noise['n_perturbed']
        else:
            r['rot_err_mean'] = 0.0
            r['trans_err_ratio_mean'] = 0.0
        rows.append(r)
    return sorted(rows, key=lambda x: x['sigma_rot_deg'])


def judge(rows):
    """按预注册判据给结论。返回 (verdict, 说明, base_psnr)"""
    base = [r for r in rows if r['sigma_rot_deg'] == 0.0]
    if not base:
        return 'incomplete', '缺 base 组（sigma=0），无法算跌幅', None
    b = base[0]['PSNR']
    for r in rows:
        r['d_psnr'] = r['PSNR'] - b
    crit = [r for r in rows if abs(r['sigma_rot_deg'] - CRIT_SIGMA) < 1e-9]
    if not crit:
        return 'incomplete', '缺 sigma={} 档位'.format(CRIT_SIGMA), b
    drop = -crit[0]['d_psnr']
    mono = all(rows[i]['PSNR'] >= rows[i + 1]['PSNR'] - 0.05
               for i in range(len(rows) - 1))
    if drop >= CRIT_DROP and mono:
        v, why = 'hold', '跌幅 {:.3f} >= {} dB 且单调退化'.format(
            drop, CRIT_DROP)
    elif drop >= CRIT_DROP:
        v, why = 'suspect', ('跌幅 {:.3f} 够大但曲线不单调，'
                             '说明噪声不是唯一变量，需查'.format(drop))
    else:
        v, why = 'refuted', ('跌幅仅 {:.3f} < {} dB，官方 3DGS 对这个量级'
                             '已足够鲁棒，没有可写空间'.format(drop, CRIT_DROP))
    return v, why, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outputs', required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    rows = collect(a.outputs, a.prefix)
    if not rows:
        print('没有可汇总的结果')
        return
    verdict, why, base = judge(rows)

    print('\n{:>9} {:>11} {:>8} {:>8} {:>7} {:>7} {:>7}'.format(
        'sigma(deg)', '实测旋转均值', '实测平移', 'PSNR', 'dPSNR',
        'SSIM', 'LPIPS'))
    for r in rows:
        print('{:>9} {:>11.3f} {:>8.4f} {:>8.3f} {:>7.3f} {:>7.4f} {:>7.4f}'
              .format(r['sigma_rot_deg'], r['rot_err_mean'],
                      r['trans_err_ratio_mean'], r['PSNR'],
                      r.get('d_psnr', 0.0), r['SSIM'], r['LPIPS']))

    tag = {'hold': '前提成立', 'refuted': '前提不成立',
           'suspect': '存疑', 'incomplete': '数据不全'}[verdict]
    print('\n判定（预注册判据：sigma={}deg 跌幅 >= {} dB）：{}'.format(
        CRIT_SIGMA, CRIT_DROP, tag))
    print('  ' + why)
    if base is not None:
        print('  base PSNR = {:.3f}（官方 truck 参考 25.19，'
              '偏差过大说明复现有问题）'.format(base))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(dict(rows=rows, verdict=verdict, why=why,
                       base_psnr=base, crit_sigma=CRIT_SIGMA,
                       crit_drop=CRIT_DROP), f, indent=2, ensure_ascii=False)
    print('\n已写入 ' + a.out)


if __name__ == '__main__':
    main()
