# Point-Based Segmentation of Intracranial Aneurysms on Vascular Surfaces

Code for *Point-Based Segmentation of Intracranial Aneurysms on Vascular Surfaces Reconstructed from TOF-MRA*.

- Point-based segmentation: PointNet++, PointNeXt, Point Transformer
- Voxel-based comparison on the same fragments: Dense 3D U-Net, MinkUNet, SSCN
- Fragment-level aneurysm classification with logistic regression on frozen encoder features

The internal dataset cannot be shared. The external dataset (RBWH) is available on OpenNeuro (ds005096).

## Repository layout

`src/preprocessing/` (point and voxel data preparation), `src/point/` and `src/voxel/` (models, training, testing),
`src/probe/` (fragment-level classification), `scripts/` (example pipeline), `configs/` (paths, voxel model settings).
Commands run from `src/`, e.g. `python -m point.train ...`.

## Installation

Python 3.11. Point models, preprocessing and the probe:

```
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Voxel models use a separate environment (CUDA 12.1, spconv, MinkowskiEngine built from source); see `requirements-voxel.txt`.

Copy `configs/env.example.sh` to `configs/env.local.sh` and set the paths. The scripts read it.

## Data format

Fragment files are plain text, one point per row:

| set | columns |
|---|---|
| internal | `global_id x y z nx ny nz label` |
| external | `x y z nx ny nz label` |

`label` is 0 for vessel and 1 for aneurysm. A dataset root contains `train/`, `test/` and a patient-level fold file:

```
fold_assignment_patient_seed42.json   {"fold_0": {"train": [file, ...], "val": [file, ...]}, ...}
```

## Pipeline

| step | script | what it does |
|---|---|---|
| 1 | `01_preprocess_point.sh` | smooth surfaces, export points, prepare labels, extract fragments, fix test points |
| 2 | `02_train_point.sh` | train the three point models (5 folds, all five augmentations) |
| 2b | `02b_aug_factorial_point.sh` | all 32 augmentation combinations (Fig. 2) |
| 3 | `03_test_point.sh` | evaluate on internal and external test sets |
| 4 | `04_preprocess_voxel.sh` | build the surface-voxel dataset |
| 5 | `05_train_test_voxel.sh` | train and evaluate the three voxel models |
| 6 | `06_probe.sh` | feature extraction and fragment-level classification |

Aneurysm labelling between steps 1 and 3 of `01_preprocess_point.sh` is manual (CloudCompare).

Outputs: per-fragment metrics (`per_sample_metrics.json` for point models, `fragment_metrics.csv` for voxel models) and `probe_auroc.csv`.

## Notes

- Test points are fixed per fragment (`make_test_points.py`) so every model is evaluated on the same 2,048 points.

## License

To be added.
