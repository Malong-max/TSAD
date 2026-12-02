#!/bin/bash
# 方向一在 12GB 机器上的完整实验排程。
# 先跑 STAGE 0 确认前提，再决定是否跑 STAGE 1/2。
set -e
cd "$(dirname "$0")/../gaussian-splatting"
PY=python
SCENES_MAIN="truck bicycle garden"      # 细长结构丰富，主战场
SCENES_EXT="train stump"                # 扩充组
IT=30000

# 分辨率按官方协议逐场景定，不做跨场景统一。
# 理由：3DGS 原论文 T&T 用原分辨率（truck 979x546），Mip-NeRF360 室外用
# downsample 4。照官方设，我们的 base 数字才能和已发表结果对上；
# 自己另定一个 -r 2 则失去这个锚点。
# 硬约束是同一场景内 base/ours/消融 必须同 -r，跨场景不必相同。
res_of() {
  case "$1" in
    truck|train) echo 1 ;;   # 979x546，原分辨率
    *)           echo 4 ;;   # m360 室外 4946x3286 -> 1237x822
  esac
}

# ---------- STAGE 0：前提确认（必须先做，约 1 次训练） ----------
# 目的：净差距会不会随训练归零。归零则方向一要重新立论。
stage0() {
  R=$(res_of truck)
  $PY train.py -s ../data/tandt/truck -m ../output/curve_truck --eval \
    -r $R --iterations $IT \
    --save_iterations 1000 2000 3000 5000 7000 15000 30000 \
    --test_iterations 7000 30000
  # -r 必须与训练一致，否则是在超分辨率下测 PSNR，净差距会虚高
  $PY ../src/eval_curve.py -m ../output/curve_truck -s ../data/tandt/truck \
    --masks ../results/masks/truck -i images -r $R \
    --iters 1000 2000 3000 5000 7000 15000 30000 \
    --out ../results/curve_truck.json
  echo "回传 results/curve_truck.json"
}

# ---------- STAGE 1：主对比（每场景 2 次训练） ----------
stage1() {
  for s in $SCENES_MAIN; do
    d=../data/m360/$s; [ -d "$d" ] || d=../data/tandt/$s
    R=$(res_of $s)
    [ -d ../results/masks/$s ] || $PY -c \
      "import sys;sys.path.insert(0,'../src');from thin_struct import build_masks;build_masks('$d/images','../results/masks/$s')"
    $PY ../src/train_thin.py -s $d -m ../output/base_$s --eval \
      -r $R --iterations $IT --save_iterations $IT --test_iterations $IT
    $PY ../src/train_thin.py -s $d -m ../output/ours_$s --eval \
      -r $R --iterations $IT --save_iterations $IT --test_iterations $IT --thin
    $PY ../src/compare_thin.py -s $d --masks ../results/masks/$s \
      --base ../output/base_$s --ours ../output/ours_$s -r $R \
      --out ../results/cmp_$s.json
  done
  echo "回传 results/cmp_*.json"
}

# ---------- STAGE 2：消融（在 truck 上做，3 次训练） ----------
stage2() {
  d=../data/tandt/truck
  R=$(res_of truck)
  $PY ../src/train_thin.py -s $d -m ../output/abl_nodir --eval -r $R \
    --iterations $IT --save_iterations $IT --thin --no_directional
  $PY ../src/train_thin.py -s $d -m ../output/abl_noshort --eval -r $R \
    --iterations $IT --save_iterations $IT --thin --no_keep_short
  $PY ../src/train_thin.py -s $d -m ../output/abl_nothr --eval -r $R \
    --iterations $IT --save_iterations $IT --thin --thin_grad_scale 1.0
  for a in nodir noshort nothr; do
    $PY ../src/eval_masked.py -m ../output/abl_$a -s $d \
      --masks ../results/masks/truck -r $R --out ../results/abl_$a.json
  done
  echo "回传 results/abl_*.json"
}

case "${1:-0}" in
  0) stage0 ;;
  1) stage1 ;;
  2) stage2 ;;
  *) echo "用法: bash run_dir1.sh [0|1|2]"; exit 1 ;;
esac
