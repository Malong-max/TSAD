"""改光栅器的屏幕空间低通常数 h_var，并校验改动确实落到了源码里。

背景：`forward.cu` 里 `constexpr float h_var = 0.3f` 被无条件加到屏幕空间
协方差对角线上（EWA 抗走样低通），使每个高斯的屏幕 FWHM 有
2.355*sqrt(0.3) = 1.29 px 的硬下限。对细长结构（fwhm_gt 3.1~3.6 px）
这是显著的，对阶跃边缘（7.4~8.3 px）可忽略 —— 正好是实测到的
fwhm_swell 尺度选择性（细长恒 >1.04、边缘恒 ~1.00）。

**必须改完重新训练，不能只改渲染。** 高斯的尺度是在 h_var=0.3 的前提下
优化出来的（它们"知道"自己会被加宽 0.548 px 而把自己学窄），只换推理时的
h_var 会引入训练/推理不一致，测出来的东西不是低通的效应。
同理也不能用超采样代替：`eval_masked.build_scene` 的注释已指出模型没在
那个尺度被监督过，而"细长结构恰恰是超分辨渲染时最先崩的部分"——
实测 truck 上 thin recall 掉 0.15，混杂淹没了信号。

用法：
  python src/set_hvar.py 0.1      改源码（自动备份原始值）
  rebuild_dgr.bat                 重编译并重装扩展
  python src/set_hvar.py --show   查看当前值
  python src/set_hvar.py 0.3      改回官方值
"""
import os
import re
import sys
import shutil
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CU = os.path.join(ROOT, 'gaussian-splatting', 'submodules',
                  'diff-gaussian-rasterization', 'cuda_rasterizer',
                  'forward.cu')
PAT = re.compile(r'(constexpr\s+float\s+h_var\s*=\s*)([0-9.]+)f(\s*;)')


def read_cur(text):
    m = PAT.search(text)
    if not m:
        return None
    return float(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('value', nargs='?', type=float)
    ap.add_argument('--show', action='store_true')
    ap.add_argument('--file', default=CU)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')

    if not os.path.exists(a.file):
        print('找不到源码:', a.file)
        sys.exit(1)
    text = open(a.file, encoding='utf-8', errors='ignore').read()
    cur = read_cur(text)
    if cur is None:
        print('没匹配到 h_var 定义，源码可能已被改过结构。请人工检查:')
        print('  ', a.file)
        sys.exit(1)
    print('当前 h_var = %gf   (屏幕 FWHM 下限 %.4f px)'
          % (cur, 2.3548 * (cur ** 0.5)))
    if a.show or a.value is None:
        return
    if abs(a.value - cur) < 1e-12:
        print('目标值与当前值相同，未改动。')
        return

    bak = a.file + '.orig'
    if not os.path.exists(bak):
        shutil.copy2(a.file, bak)
        print('已备份原始文件 ->', os.path.basename(bak))
    new = PAT.sub(lambda m: '%s%gf%s' % (m.group(1), a.value, m.group(3)),
                  text, count=1)
    if new == text:
        print('替换未生效，终止。')
        sys.exit(1)
    open(a.file, 'w', encoding='utf-8', newline='').write(new)
    # 回读校验：不信任"写了就对"
    got = read_cur(open(a.file, encoding='utf-8',
                        errors='ignore').read())
    if got is None or abs(got - a.value) > 1e-12:
        print('回读校验失败（读到 %s），已中止。' % got)
        sys.exit(1)
    print('已改为 h_var = %gf  (屏幕 FWHM 下限 %.4f px，原来 %.4f px)'
          % (got, 2.3548 * (got ** 0.5), 2.3548 * (cur ** 0.5)))
    print()
    print('下一步必须重编译，否则改动不生效：')
    print('  rebuild_dgr.bat')
    print('重编译后务必确认扩展真的换了（训练日志里的 PSNR 会变），')
    print('并且这个值下的模型要**重新训练**，不能复用 R0 的 checkpoint。')


if __name__ == '__main__':
    main()
