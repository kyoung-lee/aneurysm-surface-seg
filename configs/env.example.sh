#!/usr/bin/env bash
# Copy to configs/env.local.sh (git-ignored), fill in the paths, then: source configs/env.local.sh

export REPO_ROOT="/path/to/aneurysm-surface-seg"
export OUT_ROOT="${REPO_ROOT}/outputs"

# fragments: <root>/train/*.txt, <root>/test/*.txt, <root>/fold_assignment_patient_seed42.json
export INTERNAL_ROOT="/path/to/internal_fragments"
# external test set: <root>/test/*.txt (x y z nx ny nz label)
export RBWH_ROOT="/path/to/external_fragments"

# point preprocessing
export MESH_ROOT="/path/to/raw_meshes"          # voxel-boundary STL per case
export LABELLED_ROOT="/path/to/labelled"        # manually labelled point clouds (x y z label nx ny nz)

# voxel preprocessing (institutional data layout, see README)
export RAW_ROOT="/path/to/raw_root"             # <session>/components_all/*.stl, *NIFTI*/*.nii.gz
export SMOOTH_ROOT="/path/to/smoothing"         # Raw_Mesh_PointXYZ_Normal/, Raw_Mesh_With_Smoothing/
export PC_ROOT="/path/to/labelled_point_clouds" # prepare_labels.py output, one file per case
