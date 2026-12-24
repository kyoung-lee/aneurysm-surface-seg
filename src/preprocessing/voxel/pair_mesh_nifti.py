import argparse
import glob
import json
import os
import re
import struct

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = OUT_DIR = REPORT_DIR = None

MESHES = {
    "0207": ["0207-3D_TOF_MRA_MESH/MESH_All",
             "0207-3D_TOF_MRA_MESH_0512/components_all",
             "0207-3D_TOF_MRA_MESH_v2/stl_all"],
    "0328": ["0328-3D_TOF_MRA_MESH_0513/components_all",
             "0328-3D_TOF_MRA_MESH_v2/stl_all"],
    "1016": ["1016-3D_TOF_MRA_MESH_1017/components_all",
             "1016-3D_TOF_MRA_MESH_1023/components_all"],
}
OFFSETS = np.array(np.meshgrid([0, -1], [0, -1], [0, -1])).T.reshape(-1, 3)


def mask_id(s):
    return re.sub(r"\d{6}", "******", s)


def short(path):
    return os.path.relpath(os.path.dirname(path), ROOT)


def stl_vertices(path):
    with open(path, "rb") as fh:
        fh.read(80)
        n = struct.unpack("<I", fh.read(4))[0]
        rec = np.frombuffer(fh.read(n * 50), dtype=np.dtype(
            [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return np.unique(rec["v"].reshape(-1, 3), axis=0)


def neighbour_counts(fg, corners):
    shape = np.array(fg.shape)
    k = np.zeros(len(corners), np.int8)
    for off in OFFSETS:
        q = corners + off
        ok = np.all((q >= 0) & (q < shape), axis=1)
        hit = np.zeros(len(q), bool)
        hit[ok] = fg[q[ok, 0], q[ok, 1], q[ok, 2]]
        k += hit
    return k


def reported():
    out = {}
    for f in glob.glob(os.path.join(REPORT_DIR, "*.json")):
        st = json.load(open(f)).get("stages", {})
        raw, nii = str(st.get("raw_stl", "")), str(st.get("nifti", ""))
        if raw:
            out[os.path.splitext(os.path.basename(raw))[0]] = (
                os.path.dirname(os.path.relpath(raw, ROOT) if os.path.isabs(raw) else raw),
                os.path.dirname(os.path.relpath(nii, ROOT) if os.path.isabs(nii) else nii))
    return out


def main():
    global ROOT, OUT_DIR, REPORT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", required=True)
    ap.add_argument("--map_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--session", required=True, choices=sorted(MESHES))
    a = ap.parse_args()
    ROOT, OUT_DIR, REPORT_DIR = a.raw_root, a.out_dir, os.path.join(a.map_dir, "reports")
    session = a.session
    os.makedirs(OUT_DIR, exist_ok=True)
    rep = reported()
    mesh_dirs = MESHES[session]
    stems = sorted({os.path.splitext(os.path.basename(p))[0]
                    for m in mesh_dirs for p in glob.glob(os.path.join(ROOT, m, "*.stl"))})
    rows = []
    for i, stem in enumerate(stems):
        masks = {}
        for p in sorted(glob.glob(os.path.join(ROOT, "*NIFTI*", stem + ".nii.gz"))):
            img = nib.load(p)
            masks[short(p)] = (np.asanyarray(img.dataobj) > 0,
                               np.array(img.header.get_zooms()[:3], float), img.shape)
        rep_mesh, rep_nii = rep.get(stem, ("", ""))
        for md in mesh_dirs:
            sp = os.path.join(ROOT, md, stem + ".stl")
            if not os.path.exists(sp):
                continue
            v = stl_vertices(sp)
            if not masks:
                rows.append(dict(case=stem, mesh=md, nifti="", n_vertices=len(v)))
            for nd, (fg, zooms, shape) in masks.items():
                idx = v / zooms
                corners = np.round(idx).astype(int)
                k = neighbour_counts(fg, corners)
                rows.append(dict(
                    case=stem, mesh=md, nifti=nd, shape="x".join(map(str, shape)),
                    zooms="/".join(f"{z:.4f}" for z in zooms), n_vertices=len(k),
                    grid_residual_max=float(np.abs(idx - corners).max()),
                    n_zero=int((k == 0).sum()), n_eight=int((k == 8).sum()),
                    frac_mixed=float(((k > 0) & (k < 8)).mean()),
                    n_foreground=int(fg.sum()),
                    labeled=bool(rep_mesh), reported_mesh=rep_mesh, reported_nifti=rep_nii,
                ))
        print(f"[{i + 1}/{len(stems)}] {mask_id(stem)} nifti candidates={len(masks)}", flush=True)

    df = pd.DataFrame(rows)
    df["consistent"] = (df.n_zero == 0) & (df.n_eight == 0)
    out = os.path.join(OUT_DIR, f"mesh_nifti_pairing_{session}.csv")
    df.to_csv(out, index=False)

    print(f"\n=== session {session}: {len(stems)} cases ===")
    print("cases without any NIfTI:", df[df.nifti == ""].case.nunique())
    print("grid residual max: %.2e | frac on grid<1e-3 all rows: %s" % (
        df.grid_residual_max.max(), bool((df.grid_residual_max < 1e-3).all())))
    print("\n--- consistent (case count) per mesh x nifti folder ---")
    print(pd.crosstab(df.mesh, df.nifti, values=df.consistent, aggfunc="sum").fillna(0).astype(int).to_string())
    print("\n--- rows tested per mesh x nifti folder ---")
    print(pd.crosstab(df.mesh, df.nifti).to_string())
    n_ok = df[df.nifti != ""].groupby(["mesh", "case"]).consistent.sum()
    print("\n--- per mesh: #consistent niftis per case (0 = no matching mask, >1 = identical copies) ---")
    print(n_ok.groupby(level="mesh").value_counts().sort_index().to_string())
    lab = df[df.labeled & (df.mesh == df.reported_mesh) & (df.nifti == df.reported_nifti)]
    print(f"\nlabeled cases in session: {df[df.labeled].case.nunique()} | "
          f"reported (mesh, nifti) pair consistent: {int(lab.consistent.sum())}/{len(lab)}")
    print("saved:", out)


if __name__ == "__main__":
    main()
