#!/usr/bin/env bash
# Three voxel networks x 5 folds, then validation and test evaluation (requirements-voxel.txt environment).
set -euo pipefail
cd "$(dirname "$0")/.."; source configs/env.local.sh; cd src
V="${OUT_ROOT}/voxel_data"
for model in dense_unet3d minkunet18a sscn_unet_adapted; do
  for fold in 0 1 2 3 4; do
    python -m voxel.train --config "${model}.yaml" --dataset "${V}/runs/dataset" --split "${V}/split.json" \
      --fold "${fold}" --output_dir "${OUT_ROOT}/voxel"
    for split in val test; do
      python -m voxel.test --run_dir "${OUT_ROOT}/voxel/${model}/fold${fold}_seed42" --split "${split}"
    done
  done
done
