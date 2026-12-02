#!/usr/bin/env bash
# STEP3 收尾：残差归因 + E3（固化位姿重训）
#
# 为什么要重跑一次联合优化，而不是直接用 output/po_on_r0.5：
#   那个 pose_learned.json 是旧版 train_pose_opt.py 产出的，只有 4 个汇总
#   数字，没有 per_cam。残差归因和 E3 bake 都按 image_name 逐相机对齐，
#   缺 per_cam 两件都做不了（bake_learned 会 SystemExit）。
#   噪声侧同理：0.5° 档的 pose_noise.json 不在 output 里，r0.1 那份也没
#   per_cam。重跑这一次会把两侧的逐相机记录一起补上。
#
# 三步有严格依赖，不能跳：
#   A  0.5° 噪声 + 联合优化，30000 iter
#      -> per_cam 齐全的 pose_noise.json / pose_learned.json，以及实测 PSNR
#   B  pose_residual：算校正后还剩多少位姿误差
#      -> 判"残差 4 dB 是位姿精度问题还是不可逆几何损伤"
#   C  E3：把学到的增量固化进位姿后从头重训
#      -> 不靠退化曲线插值，实测残余位姿误差的纯代价，验 B 的结论
#
# seed 必须全程一致（默认 0）。E3 要注入的是与 A **同一份**噪声，
# 否则固化的增量对不上那份噪声，测出来的数没有含义。
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PY:-python}
SCENE=$ROOT/data/tandt/truck
RES=1
ITERS=30000
SEED=0
ROT=0.5
TRANS=0.005

OPT=$ROOT/output/po_r0.5_pc      # A：带 per_cam 的联合优化（不覆盖旧目录）
E3=$ROOT/output/e3_baked         # C：固化位姿重训

render_and_metric () {
  local d=$1
  if [ ! -f "$d/results.json" ]; then
    (cd "$ROOT/gaussian-splatting" && \
     $PY render.py -m "$d" --skip_train --quiet && \
     $PY metrics.py -m "$d")
  fi
}

# ---------- A：联合优化，产出 per_cam ----------
if [ -f "$OPT/point_cloud/iteration_${ITERS}/point_cloud.ply" ]; then
  echo "[A] 跳过已完成：$OPT"
else
  echo "[A] ===== 0.5° + 联合优化，${ITERS} iter ====="
  $PY src/train_pose_opt.py -s "$SCENE" -m "$OPT" --eval -r $RES \
      --iterations $ITERS --quiet \
      --rot_deg $ROT --trans_ratio $TRANS --noise_seed $SEED --opt_pose
fi
render_and_metric "$OPT"

# 落盘检查：per_cam 不齐就没必要往下跑，早停比跑三小时再报错好
$PY - "$OPT" <<'EOF'
import json, os, sys
d = sys.argv[1]
for fn, who in (('pose_noise.json', '噪声'), ('pose_learned.json', '学到的增量')):
    p = os.path.join(d, fn)
    if not os.path.exists(p):
        raise SystemExit('[A] 缺 ' + p)
    j = json.load(open(p, encoding='utf-8'))
    pc = j.get('per_cam')
    if not pc:
        raise SystemExit('[A] {} 里没有 per_cam，{}侧逐相机记录没落盘'.format(p, who))
    print('[A] {} per_cam = {} 个相机'.format(fn, len(pc)))
EOF

# ---------- B：残差归因 ----------
echo "[B] ===== 残余位姿误差 ====="
PSNR_ON=$($PY -c "
import json,sys
j=json.load(open(r'$OPT/results.json',encoding='utf-8'))
print(list(j.values())[0]['PSNR'])
")
echo "[B] 实验组实测 PSNR = $PSNR_ON"
$PY src/pose_residual.py \
    --noise "$OPT/pose_noise.json" \
    --learned "$OPT/pose_learned.json" \
    --psnr_on "$PSNR_ON" \
    --out "$ROOT/results/pose_residual_truck.json"

# ---------- C：E3，固化位姿后从头重训 ----------
if [ -f "$E3/point_cloud/iteration_${ITERS}/point_cloud.ply" ]; then
  echo "[C] 跳过已完成：$E3"
else
  echo "[C] ===== E3：固化增量后重训（同 seed 同噪声） ====="
  $PY src/train_pose.py -s "$SCENE" -m "$E3" --eval -r $RES \
      --iterations $ITERS --quiet \
      --rot_deg $ROT --trans_ratio $TRANS --noise_seed $SEED \
      --bake "$OPT/pose_learned.json"
fi
render_and_metric "$E3"

echo
echo "[汇总] base 25.447 / 噪声无优化 17.881 / 联合优化 $PSNR_ON"
$PY -c "
import json
j=json.load(open(r'$E3/results.json',encoding='utf-8'))
print('[汇总] E3 固化位姿重训', list(j.values())[0]['PSNR'])
print()
print('怎么读：E3 ≈ 联合优化 -> 残差由残余位姿误差解释，方法攻位姿精度')
print('        E3 明显更高   -> 联合优化被训练动态拖累（热身期错位姿已固化进高斯），')
print('                        方法该攻优化过程本身，不是终点精度')
"
