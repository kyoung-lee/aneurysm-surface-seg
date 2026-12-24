import glob
import hashlib
import json
import os


def resolve_fold_json(root, fold_json=None):
    if fold_json:
        if not os.path.isfile(fold_json):
            raise FileNotFoundError(f"fold json not found: {fold_json}")
        return fold_json
    hits = sorted(glob.glob(os.path.join(root, "fold_assignment_patient_seed*.json")))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one fold_assignment_patient_seed*.json in {root}, found {hits}")
    return hits[0]


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def internal_files(root, mode, fold_idx=0, num_folds=5, fold_json=None):
    if mode == "test":
        data_dir = os.path.join(root, "test")
        files = sorted(f for f in os.listdir(data_dir) if f.endswith(".txt"))
        if not files:
            raise FileNotFoundError(f"no .txt in {data_dir}")
        return [os.path.join(data_dir, f) for f in files]
    if mode not in ("train", "val"):
        raise ValueError(f"Invalid mode: {mode}")

    data_dir = os.path.join(root, "train")
    on_disk = set(f for f in os.listdir(data_dir) if f.endswith(".txt"))
    path = resolve_fold_json(root, fold_json)
    with open(path) as fh:
        folds = json.load(fh)
    if len(folds) != num_folds:
        raise ValueError(f"{path} has {len(folds)} folds, num_folds={num_folds}")
    key = f"fold_{fold_idx}"
    if key not in folds:
        raise KeyError(f"{key} not in {path}")
    tr, va = folds[key]["train"], folds[key]["val"]
    if set(tr) & set(va):
        raise ValueError(f"{key}: {len(set(tr) & set(va))} files in both train and val")
    if set(tr) | set(va) != on_disk:
        raise ValueError(f"{key}: train+val ({len(set(tr) | set(va))}) != files in {data_dir} ({len(on_disk)})")
    all_val = [f for k in folds for f in folds[k]["val"]]
    if sorted(all_val) != sorted(on_disk):
        raise ValueError(f"{path}: validation folds do not partition {data_dir}")
    return [os.path.join(data_dir, f) for f in sorted(tr if mode == "train" else va)]
