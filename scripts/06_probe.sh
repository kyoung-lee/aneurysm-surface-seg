#!/usr/bin/env bash
# Fragment-level classification on frozen encoder features (50 aneurysm + 100 aneurysm-free test-patient fragments).
# FRAGMENTS: json {"aneurysm_files": [...], "selected_vessel_files": [...]};
# VESSEL_DATASET: voxel dataset of the aneurysm-free fragments (built with 04_preprocess_voxel.sh steps 3-4).
set -euo pipefail
cd "$(dirname "$0")/.."; source configs/env.local.sh; cd src
FRAGMENTS="${FRAGMENTS:?set FRAGMENTS}"; VESSEL_DATASET="${VESSEL_DATASET:?set VESSEL_DATASET}"
F="${OUT_ROOT}/probe"
for model in pointnet2 pointnext point_transformer; do
  for fold in 0 1 2 3 4; do
    ckpt=$(ls "${OUT_ROOT}"/point/"${model}"/fold_"${fold}"_*/checkpoints/best_dice_model.pth)
    python -m probe.extract_point_features --model "${model}" --checkpoint "${ckpt}" \
      --fragments "${FRAGMENTS}" --out "${F}/${model}_fold${fold}.npz"
  done
done
for model in dense_unet3d minkunet18a sscn_unet_adapted; do      # voxel environment
  for fold in 0 1 2 3 4; do
    python -m probe.extract_voxel_features --run_dir "${OUT_ROOT}/voxel/${model}/fold${fold}_seed42" \
      --aneurysm_dataset "${OUT_ROOT}/voxel_data/runs/dataset" --vessel_dataset "${VESSEL_DATASET}" \
      --ref_features "${F}/pointnet2_fold0.npz" --out "${F}/${model}_fold${fold}.npz"
  done
done
python -m probe.logistic_probe --groups "${F}/dense_unet3d_fold0.npz" --out "${F}/probe_auroc.csv" \
  --features "PointNet++=${F}/pointnet2_fold*.npz" --features "PointNeXt=${F}/pointnext_fold*.npz" \
  --features "Point Transformer=${F}/point_transformer_fold*.npz" \
  --features "Dense 3D U-Net=${F}/dense_unet3d_fold*.npz" --features "MinkUNet=${F}/minkunet18a_fold*.npz" \
  --features "SSCN=${F}/sscn_unet_adapted_fold*.npz"
