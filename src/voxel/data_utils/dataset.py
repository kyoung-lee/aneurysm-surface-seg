import csv
import json
import os

import numpy as np


STORED_TO_TRAIN = {1: 0, 2: 1}
IGNORE_INDEX = -100
TRAIN_CLASS_NAMES = ("vessel", "aneurysm")


class DataCheckError(RuntimeError):
    pass


def read_index(dataset_run):
    path = os.path.join(dataset_run, "summary", "dataset_index.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows, path


class Fragment:
    def __init__(self, row, dataset_run, expect_schema=None, expect_policy=None):
        self.row = row
        self.frag_dir = row["frag_dir"]
        self.split = row["split"]
        self.patient_id = row["patient_id"]
        self.case = row["case"]
        d = os.path.join(dataset_run, "frags", self.frag_dir)
        self.path = d

        with open(os.path.join(d, "manifest.json")) as f:
            man = json.load(f)
        if expect_schema and man.get("schema") != expect_schema:
            raise DataCheckError(f"{self.frag_dir}: schema {man.get('schema')} != {expect_schema}")
        if expect_policy and man.get("policy") != expect_policy:
            raise DataCheckError(f"{self.frag_dir}: policy {man.get('policy')} != {expect_policy}")

        vi = np.load(os.path.join(d, "voxel_input.npz"))
        vl = np.load(os.path.join(d, "voxel_labels.npz"))
        mp = np.load(os.path.join(d, "mapping.npz"))

        self.occupancy = vi["occupancy"].astype(np.uint8)
        self.roi_offset = vi["roi_offset"].astype(np.int64)
        self.roi_shape = tuple(int(x) for x in vi["roi_shape"])
        self.zooms = vi["zooms"].astype(np.float64)

        self.voxel_id = mp["voxel_id"].astype(np.int64)
        self.coords = mp["voxel_roi_ijk"].astype(np.int64)

        sem = vl["semantic_label"]
        c = self.coords
        self.stored_label = sem[c[:, 0], c[:, 1], c[:, 2]].astype(np.int8)
        self.eval_mask = vl["eval_mask"][c[:, 0], c[:, 1], c[:, 2]].astype(bool)
        tgt = np.full(len(c), IGNORE_INDEX, dtype=np.int64)
        for s, t in STORED_TO_TRAIN.items():
            tgt[self.stored_label == s] = t
        self.target = tgt
        vid_grid = vl["voxel_id"]

        self._validate(vi, vl, mp, vid_grid, sem)

    def _validate(self, vi, vl, mp, vid_grid, sem):
        f = self.frag_dir
        occ = self.occupancy
        n = int(occ.sum())
        errs = []
        if occ.shape != self.roi_shape:
            errs.append(f"occupancy shape {occ.shape} != roi_shape {self.roi_shape}")
        if not set(np.unique(occ).tolist()) <= {0, 1}:
            errs.append("occupancy not binary")
        for name, arr in (("voxel_labels", vl["roi_offset"]), ("mapping", mp["roi_offset"])):
            if not np.array_equal(arr, self.roi_offset):
                errs.append(f"roi_offset differs in {name}")
        if len(self.voxel_id) != n:
            errs.append(f"mapping voxels {len(self.voxel_id)} != occupancy sum {n}")
        if not np.array_equal(self.voxel_id, np.arange(len(self.voxel_id))):
            errs.append("mapping.voxel_id is not arange(N)")
        c = self.coords
        if (c < 0).any() or (c >= np.array(self.roi_shape)).any():
            errs.append("coords outside ROI")
        else:
            if not (occ[c[:, 0], c[:, 1], c[:, 2]] == 1).all():
                errs.append("a mapping voxel is not occupied")
            if not np.array_equal(vid_grid[c[:, 0], c[:, 1], c[:, 2]], self.voxel_id):
                errs.append("voxel_id grid disagrees with mapping at coords")
            flat = np.ravel_multi_index(c.T, self.roi_shape)
            if len(np.unique(flat)) != len(flat):
                errs.append("duplicate coords")
        if not np.array_equal(mp["voxel_ijk"] - self.roi_offset, c):
            errs.append("voxel_ijk - roi_offset != voxel_roi_ijk")
        if not np.array_equal(occ == 1, sem != 0):
            errs.append("occupancy != fixed voxel set (semantic_label != 0)")
        if not np.array_equal(self.eval_mask, np.isin(self.stored_label, (1, 2))):
            errs.append("eval_mask != stored label in {1,2}")
        if (vid_grid[occ == 0] != -1).any():
            errs.append("voxel_id defined outside the fixed set")
        if not set(np.unique(self.stored_label).tolist()) <= {-1, 1, 2}:
            errs.append("stored label outside {-1,1,2} on fixed set")
        if errs:
            raise DataCheckError(f"{f}: " + "; ".join(errs))

    @property
    def n(self):
        return len(self.voxel_id)


def load_fragments(dataset_run, frag_dirs, expect_schema=None, expect_policy=None):
    rows, _ = read_index(dataset_run)
    by_dir = {r["frag_dir"]: r for r in rows}
    missing = [d for d in frag_dirs if d not in by_dir]
    if missing:
        raise DataCheckError(f"{len(missing)} split fragments not in dataset index")
    bad = [d for d in frag_dirs if by_dir[d]["status"] != "OK"]
    if bad:
        raise DataCheckError(f"{len(bad)} fragments with status != OK")
    return [Fragment(by_dir[d], dataset_run, expect_schema, expect_policy) for d in frag_dirs]


def iterate_batches(frags, batch_size, shuffle, rng=None):
    order = np.arange(len(frags))
    if shuffle:
        rng.shuffle(order)
    for s in range(0, len(order), batch_size):
        yield [frags[i] for i in order[s:s + batch_size]]
