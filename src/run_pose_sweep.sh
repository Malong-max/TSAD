#!/usr/bin/env bash
# 方向 A 前提验证：位姿噪声 -> 重建质量退化曲线
#
# 判据（先写下来，跑完再看，不许事后改）：
#   前提成立 = 曲线足够陡且单调。具体地，sigma_rot=0.5deg 档位
#   相对 base 的 PSNR 跌幅 >= 1.5 dB。
#   理由：跌幅小于 1.5 dB 说明官方 3DGS 本身已经对这个量级的位姿误差
#   足够鲁棒，那"提升鲁棒性"就没有可写的空间。
#   1.5 dB 也是三区论文里一个方法能站住的常见增益量级。
#
# 旋转和平移按固定比 1deg : 0.01R 同步加，先扫一条主曲线确认陡峭度；
# 前提过了再拆开做单因素消融（那是方法阶段的事）。
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PY:-python}
SCENE=$ROOT/data/tandt/truck
RES=1                 # truck 原分辨率，与官方协议一致，base 应接近 25.19
ITERS=30000
SEED=0

# sigma_rot(度)，0 为 base 组（走完全未修改的官方路径）
LEVELS="0 0.1 0.25 0.5 1.0 2.0"

for L in $LEVELS; do
  TR=$($PY -c "print($L*0.01)")
  OUT=$ROOT/output/pose_s${SEED}_r${L}
  if [ -f "$OUT/point_cloud/iteration_${ITERS}/point_cloud.ply" ]; then
    echo "[sweep] 跳过已完成：$OUT"
  else
    echo "[sweep] ===== sigma_rot=${L}deg trans_ratio=${TR} ====="
    $PY src/train_pose.py -s "$SCENE" -m "$OUT" --eval -r $RES \
        --iterations $ITERS --rot_deg "$L" --trans_ratio "$TR" \
        --noise_seed $SEED
  fi
  # 渲染 + 官方指标。位姿噪声只加在训练位姿上，测试位姿是 GT，
  # 所以这里量的就是"场景本身被破坏了多少"。
  if [ ! -f "$OUT/results.json" ]; then
    (cd gaussian-splatting && \
     $PY render.py -m "$OUT" --skip_train --quiet && \
     $PY metrics.py -m "$OUT")
  fi
done

echo
echo "[sweep] 全部完成，汇总："
$PY src/pose_curve.py --outputs $ROOT/output --prefix pose_s${SEED}_r \
    --out $ROOT/results/pose_curve_truck.json
