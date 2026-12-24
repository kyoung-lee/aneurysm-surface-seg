#!/usr/bin/env bash
# All 32 combinations of the five augmentations (Fig. 2): 32 cells x 3 models x 5 folds.
set -euo pipefail
cd "$(dirname "$0")/.."; source configs/env.local.sh; cd src
for model in pointnet2 pointnext point_transformer; do
  for cell in $(seq 0 31); do
    aug=(); extra=(--no_scale_shift); name=()
    (( cell & 1 ))  && { extra=(); name+=(ss); }
    (( cell & 2 ))  && { aug+=(flip); name+=(flip); }
    (( cell & 4 ))  && { aug+=(transpose); name+=(tr); }
    (( cell & 8 ))  && { aug+=(rotation); name+=(rot); }
    (( cell & 16 )) && { aug+=(jitter); name+=(jit); }
    tag=$(IFS=_; echo "${name[*]:-none}")
    for fold in 0 1 2 3 4; do
      python -m point.train --model "${model}" --fold_idx "${fold}" --internal_root "${INTERNAL_ROOT}" \
        --aug "${aug[@]}" "${extra[@]}" --output_dir "${OUT_ROOT}/aug_factorial/${tag}"
    done
  done
done
