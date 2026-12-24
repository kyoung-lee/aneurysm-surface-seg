import argparse
import json

from voxel.common import sha256_file, sha256_json, write_json
from voxel.data_utils.dataset import read_index


def verify(split, dataset_run):
    rows, _ = read_index(dataset_run)
    pid = {r["frag_dir"]: r["patient_id"] for r in rows}
    orig = {r["frag_dir"]: r["split"] for r in rows}
    test = split["test"]
    train_all = {d for d, s in orig.items() if s == "train"}
    problems = []
    if set(test) != {d for d, s in orig.items() if s == "test"}:
        problems.append("test differs from the dataset's test split")
    val_union = []
    ptest = {pid[d] for d in test}
    for k, f in split["folds"].items():
        tr, va = set(f["train"]), set(f["val"])
        if tr & va or (tr | va) != train_all:
            problems.append(f"{k}: train/val not a partition of the train fragments")
        ptr, pva = {pid[d] for d in tr}, {pid[d] for d in va}
        if ptr & pva:
            problems.append(f"{k}: {len(ptr & pva)} patients in train and val")
        if (ptr | pva) & ptest:
            problems.append(f"{k}: patient overlap with test")
        val_union += f["val"]
    if sorted(val_union) != sorted(train_all):
        problems.append("val parts are not a disjoint cover of the train fragments")
    if split["content_sha256"] != sha256_json({"folds": split["folds"], "test": test}):
        problems.append("content hash mismatch")
    if problems:
        raise SystemExit("split verification failed: " + "; ".join(problems))


def build(point_folds, dataset_run):
    with open(point_folds) as f:
        src = json.load(f)
    rows, index_path = read_index(dataset_run)
    by_file = {r["fragment"].split("/", 1)[1]: r for r in rows}
    ds_train = {k for k, r in by_file.items() if r["split"] == "train"}
    ds_test = {k for k, r in by_file.items() if r["split"] == "test"}
    folds = {}
    for k in sorted(src):
        v = src[k]
        if set(v["train"]) | set(v["val"]) != ds_train or set(v["train"]) & set(v["val"]):
            raise SystemExit(f"{k}: point folds do not partition the dataset train fragments")
        folds[k] = {"train": sorted(by_file[x]["frag_dir"] for x in v["train"]),
                    "val": sorted(by_file[x]["frag_dir"] for x in v["val"])}
    test = sorted(by_file[x]["frag_dir"] for x in ds_test)
    out = {"dataset_index_sha256": sha256_file(index_path, 16),
           "source_split_sha256": sha256_file(point_folds, 16),
           "folds": folds, "test": test}
    out["content_sha256"] = sha256_json({"folds": folds, "test": test})
    verify(out, dataset_run)
    return out


def load(path, dataset_run):
    with open(path) as f:
        s = json.load(f)
    verify(s, dataset_run)
    return s


def parts(split, fold):
    f = split["folds"][f"fold_{fold}"]
    return {"train": f["train"], "val": f["val"], "test": split["test"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--point_folds", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    s = build(a.point_folds, a.dataset)
    write_json(a.out, s)
    print("written", a.out, s["content_sha256"])
