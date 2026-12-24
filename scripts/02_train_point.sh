#!/usr/bin/env bash
# Three point-based networks x 5 folds with all five augmentations (the setting used for testing).
set -euo pipefail
cd "$(dirname "$0")/.."; source configs/env.local.sh; cd src
for model in pointnet2 pointnext point_transformer; do
  for fold in 0 1 2 3 4; do
    python -m point.train --model "${model}" --fold_idx "${fold}" --internal_root "${INTERNAL_ROOT}" \
      --aug flip transpose rotation jitter --output_dir "${OUT_ROOT}/point"
  done
done
