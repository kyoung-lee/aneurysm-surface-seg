#!/usr/bin/env bash
# Surface meshes -> labelled point-cloud fragments -> fixed test points.
set -euo pipefail
cd "$(dirname "$0")/.."; source configs/env.local.sh; cd src
W="${OUT_ROOT}/preprocess"

# 1) clean + smooth every raw voxel-boundary mesh, export vertices and normals
mkdir -p "${W}/smoothed" "${W}/points"
for stl in "${MESH_ROOT}"/*.stl; do
  name=$(basename "${stl}" .stl)
  python -m preprocessing.point.smooth_surface -i "${stl}" -o "${W}/smoothed/${name}.stl"
  python -m preprocessing.point.mesh_to_points -i "${W}/smoothed/${name}.stl" -o "${W}/points/${name}.csv"
done

# 2) manual step: label aneurysm vertices in CloudCompare, export x y z label nx ny nz to ${LABELLED_ROOT}

# 3) reorder columns, assign global ids, flip normals outward
python -m preprocessing.point.prepare_labels -i "${LABELLED_ROOT}" -o "${W}/prepared" --prefix 0001

# 4) one fragment per aneurysm
python -m preprocessing.point.extract_fragments -i "${W}/prepared" -o "${W}/fragments"

# 5) arrange fragments as ${INTERNAL_ROOT}/{train,test}/ with a patient-level fold json (see README), then
python -m preprocessing.point.make_test_points --roots "${INTERNAL_ROOT}" "${RBWH_ROOT}" \
  --out "${OUT_ROOT}/test_points_npoint2048.npz"
