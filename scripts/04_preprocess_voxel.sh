#!/usr/bin/env bash
# Surface-voxel dataset on the same fragments (institutional data layout, see README).
set -euo pipefail
cd "$(dirname "$0")/.."; source configs/env.local.sh; cd src
V="${OUT_ROOT}/voxel_data"; MAP="${V}/point_voxel_map"; AUDIT="${V}/pairing"; RUNS="${V}/runs"

# 1) labelled points -> original voxel grid
python -m preprocessing.voxel.point_to_voxel_map --raw_root "${RAW_ROOT}" --smooth_root "${SMOOTH_ROOT}" \
  --pc_root "${PC_ROOT}" --out_dir "${MAP}"
# 2) raw mesh <-> NIfTI mask pairs, per acquisition batch
for s in 0207 0328 1016; do
  python -m preprocessing.voxel.pair_mesh_nifti --raw_root "${RAW_ROOT}" --map_dir "${MAP}" --out_dir "${AUDIT}" --session "${s}"
done
# 3) fragment -> case index
python -m preprocessing.voxel.index_fragments --run-id cases --internal_root "${INTERNAL_ROOT}" --map_dir "${MAP}" --out_root "${RUNS}"
# 4) per fragment: surface voxels, then labels and dataset files
python - "${RUNS}/cases/fragment_index.csv" <<'PY' > "${V}/fragments.tsv"
import sys, pandas as pd
d = pd.read_csv(sys.argv[1], dtype={"case": str})
for r in d[d.status == "OK"].itertuples():
    print(r.case, r.fragment, r.frag_dir, sep="\t")
PY
while IFS=$'\t' read -r case frag fdir; do
  python -m preprocessing.voxel.build_case --case "${case}" --fragment "${frag}" --frag-dir "${fdir}" --run-id cases \
    --raw_root "${RAW_ROOT}" --internal_root "${INTERNAL_ROOT}" --map_dir "${MAP}" --audit_dir "${AUDIT}" --out_root "${RUNS}"
  python -m preprocessing.voxel.build_dataset --diag-run cases --frag-dir "${fdir}" --run-id dataset --out_root "${RUNS}"
done < "${V}/fragments.tsv"
python -m preprocessing.voxel.aggregate_dataset --diag-run cases --run-id dataset --out_root "${RUNS}"
# 5) voxel split = the point models' patient-level folds
python -m voxel.data_utils.folds --point_folds "${INTERNAL_ROOT}/fold_assignment_patient_seed42.json" \
  --dataset "${RUNS}/dataset" --out "${V}/split.json"
