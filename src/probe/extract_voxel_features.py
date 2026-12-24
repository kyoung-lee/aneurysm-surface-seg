import argparse
import os
import re

import numpy as np
import torch
import yaml

from voxel.data_utils.dataset import load_fragments
from voxel.models.dense_unet import pad_to_multiple
from voxel.models.factory import build_model


class AlignmentCheckError(RuntimeError):
    pass


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(name)[0]).strip("_")


def reference_samples(ref_npz):
    d = np.load(ref_npz, allow_pickle=True)
    ids = [str(x) for x in d["file_ids"]]
    y = d["labels"].astype(int)
    frag_dirs = [("test__" if lab == 1 else "vessel__") + sanitize(i) for i, lab in zip(ids, y)]
    return ids, y, frag_dirs


def load_samples(ref_npz, aneu_run, vessel_run, schema, policy):
    ids, y, frag_dirs = reference_samples(ref_npz)
    pos = [d for d, lab in zip(frag_dirs, y) if lab == 1]
    neg = [d for d, lab in zip(frag_dirs, y) if lab == 0]
    by_dir = {f.frag_dir: f for f in load_fragments(aneu_run, pos, schema, policy)}
    by_dir.update({f.frag_dir: f for f in load_fragments(vessel_run, neg, schema, policy)})
    frags = [by_dir[d] for d in frag_dirs]
    for f, lab in zip(frags, y):
        want = "test" if lab == 1 else "vessel"
        if f.split != want:
            raise AlignmentCheckError(f"{f.frag_dir}: split {f.split} != {want}")
        n_aneu = int((f.stored_label == 2).sum())
        if (lab == 1) != (n_aneu > 0):
            raise AlignmentCheckError(f"{f.frag_dir}: label {lab} but {n_aneu} aneurysm voxels")
    return ids, y, frag_dirs, frags


def floor_cells(coords, s):
    return {tuple(r) for r in np.unique(coords // s, axis=0).tolist()}


def bottleneck_module(arch, net):
    if arch == "dense_unet3d":
        return net.enc[-1], 8
    if arch == "minkunet18a":
        return net.block4, 16
    if arch == "sscn_unet_adapted":
        lv = net.unet
        while lv.has_child:
            lv = lv.child
        if lv.pre[-1].conv.out_channels != net.planes[-1]:
            raise AlignmentCheckError("SSCN deepest level channel mismatch")
        return lv, 2 ** net.n_down
    raise ValueError(arch)


def extract_one(arch, model, mod, stride, f):
    cap = {}
    h = mod.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o))
    try:
        with torch.no_grad():
            model([f])
    finally:
        h.remove()
    o = cap["o"]
    expect = floor_cells(f.coords, stride)
    rec = {"n_voxels": int(f.n), "n_cells_expected": len(expect)}

    if arch == "dense_unet3d":
        feat = o[0]
        vol, _ = pad_to_multiple(f.occupancy, stride)
        D, H, W = vol.shape
        mask = vol.reshape(D // stride, stride, H // stride, stride, W // stride, stride).max((1, 3, 5)) > 0
        if tuple(mask.shape) != tuple(feat.shape[1:]):
            raise AlignmentCheckError(f"{f.frag_dir}: mask {mask.shape} != bottleneck {tuple(feat.shape[1:])}")
        got = {tuple(r) for r in np.argwhere(mask).tolist()}
        if got != expect:
            raise AlignmentCheckError(f"{f.frag_dir}: Dense mask cells != floor(coords/8) "
                                      f"({len(got)} vs {len(expect)}, sym diff {len(got ^ expect)})")
        m = torch.as_tensor(mask, device=feat.device)
        sel = feat[:, m]
        rec.update(n_cells=int(m.sum()), grid=list(mask.shape))
        pooled = {"surface": (sel.max(1).values, sel.mean(1))}
    elif arch == "minkunet18a":
        ts = tuple(int(t) for t in o.tensor_stride)
        if ts != (stride,) * 3:
            raise AlignmentCheckError(f"{f.frag_dir}: Mink tensor stride {ts} != {stride}")
        C = o.C.cpu().numpy()
        if (C[:, 0] != 0).any() or (C[:, 1:] % stride).any():
            raise AlignmentCheckError(f"{f.frag_dir}: Mink coords not batch 0 / not multiples of {stride}")
        got = {tuple(r) for r in (C[:, 1:] // stride).tolist()}
        if got != expect or len(C) != len(expect):
            raise AlignmentCheckError(f"{f.frag_dir}: Mink sites != floor(coords/16) "
                                      f"({len(C)} vs {len(expect)}, sym diff {len(got ^ expect)})")
        sel = o.F
        rec.update(n_cells=int(len(C)))
        pooled = {"surface": (sel.max(0).values, sel.mean(0))}
    else:
        idx = o.indices.cpu().numpy()
        if (idx[:, 0] != 0).any():
            raise AlignmentCheckError(f"{f.frag_dir}: SSCN batch index != 0")
        got = {tuple(r) for r in idx[:, 1:].tolist()}
        if got != expect or len(idx) != len(expect):
            raise AlignmentCheckError(f"{f.frag_dir}: SSCN sites != floor(coords/8) "
                                      f"({len(idx)} vs {len(expect)}, sym diff {len(got ^ expect)})")
        sel = o.features
        rec.update(n_cells=int(len(idx)))
        pooled = {"surface": (sel.max(0).values, sel.mean(0))}

    out = {k: (a.float().cpu().numpy(), b.float().cpu().numpy()) for k, (a, b) in pooled.items()}
    for k, (a, b) in out.items():
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise AlignmentCheckError(f"{f.frag_dir}: non-finite pooled feature ({k})")
    return out, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="voxel training run (config.yaml, checkpoints/best.pt)")
    ap.add_argument("--aneurysm_dataset", required=True, help="voxel dataset with the aneurysm (test__) fragments")
    ap.add_argument("--vessel_dataset", required=True, help="voxel dataset with the vessel-only (vessel__) fragments")
    ap.add_argument("--ref_features", required=True, help="point feature npz fixing fragment order")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda")
    with open(os.path.join(a.run_dir, "config.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    ids, y, frag_dirs, frags = load_samples(a.ref_features, a.aneurysm_dataset, a.vessel_dataset,
                                            cfg["data"]["schema"], cfg["data"]["policy"])
    arch = cfg["model"]["arch"]
    model = build_model(cfg["model"]).to(device)
    ck = torch.load(os.path.join(a.run_dir, "checkpoints", "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    mod, stride = bottleneck_module(arch, model.net)

    fmax, favg = [], []
    for f in frags:
        pooled, _ = extract_one(arch, model, mod, stride, f)
        fmax.append(pooled["surface"][0])
        favg.append(pooled["surface"][1])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, features_max=np.stack(fmax), features_avg=np.stack(favg), labels=y.astype(np.int64),
             point_counts=np.array([f.n for f in frags], dtype=np.int64),
             file_ids=np.array(ids), frag_dirs=np.array(frag_dirs),
             cases=np.array([f.case for f in frags]))
    print(f"saved {a.out}: {len(frags)} fragments, feature dim {len(fmax[0])}")


if __name__ == "__main__":
    main()
