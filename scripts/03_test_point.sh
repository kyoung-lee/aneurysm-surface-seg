#!/usr/bin/env bash
# Evaluate every fold model on the internal and external test sets at the fixed 2,048 points.
set -euo pipefail
cd "$(dirname "$0")/.."; source configs/env.local.sh; cd src
for model in pointnet2 pointnext point_transformer; do
  for ckpt in "${OUT_ROOT}"/point/"${model}"/fold_*/checkpoints/best_dice_model.pth; do
    python -m point.test --model "${model}" --model_path "${ckpt}" \
      --point_index "${OUT_ROOT}/test_points_npoint2048.npz" \
      --internal_root "${INTERNAL_ROOT}" --rbwh_root "${RBWH_ROOT}" --output_dir "${OUT_ROOT}/point_test"
  done
done
