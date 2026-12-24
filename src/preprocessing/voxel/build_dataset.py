import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from preprocessing.voxel import label_mapping as em
from preprocessing.voxel.voxel_io import write_voxels_stl

OUT_ROOT = None
POLICY = "aneurysm_priority_v1"
SCHEMA = "surface_voxel_dataset_v1"
MAP_STATUS = {
    "mapped": 0,
    "collision_same_label": 1,
    "collision_conflicting_labels": 2,
    "no_global_id_deleted_or_other": 3,
    "no_global_id_clean_removed": 4,
    "no_global_id_unknown": 5,
}
SPECIAL_FACE_POLICY = ("cavity and image_boundary faces are faces of the ORIGINAL raw mesh (full-mask boundary); "
                       "v1 keeps them in P(v) like exterior faces and flags them (voxel n_special_faces, face bg_type). "
                       "No crop / fragment-cut / shell-inner face is ever used: every face comes from the full mask "
                       "and is checked to exist in the raw mesh.")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_ply_rgb(path, xyz, rgb):
    xyz = np.asarray(xyz, float)
    rgb = np.asarray(rgb, np.uint8).reshape(-1, 3)
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(xyz, rgb):
            fh.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
    return len(xyz)


def pct(n, d):
    return dict(n=int(n), denom=int(d), pct=round(100.0 * n / d, 3) if d else None)


def csr(owner, member, n_owner):
    o = np.asarray(owner, np.int64)
    m = np.asarray(member, np.int64)
    order = np.lexsort((m, o))
    ptr = np.zeros(n_owner + 1, np.int64)
    np.add.at(ptr, o + 1, 1)
    return np.cumsum(ptr), m[order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-run", required=True)
    ap.add_argument("--frag-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out_root", required=True, help="same --out_root as build_case.py")
    args = ap.parse_args()
    global OUT_ROOT
    OUT_ROOT = args.out_root

    dg = os.path.join(OUT_ROOT, args.diag_run, "frags", args.frag_dir)
    out = os.path.join(OUT_ROOT, args.run_id, "frags", args.frag_dir)
    if os.path.exists(out):
        raise SystemExit(f"exists, refusing to overwrite: {out}")
    for sub in ("stl", "tables"):
        os.makedirs(os.path.join(out, sub))

    man = json.load(open(os.path.join(dg, "manifest.json")))
    conv = man["conventions"]
    zooms = np.array(man["nifti_header"]["zooms"], float)
    cshape = tuple(np.array(man["nifti_header"]["shape"]) + 1)
    roi_lo = np.array(conv["roi_offset"])
    roi_shape = tuple(conv["roi_shape"])
    X = pd.read_csv(os.path.join(dg, "tables", "voxels_roi.csv"))
    Fc = pd.read_csv(os.path.join(dg, "tables", "faces_roi.csv"))
    Vd = pd.read_csv(os.path.join(dg, "tables", "vertices_roi.csv"))
    P0 = pd.read_csv(os.path.join(dg, "tables", "point_input_raw_corners.csv"))
    occ_diag = np.load(os.path.join(dg, "surface_voxel_roi.npz"))["input_occupancy_any_fragment_corner"].astype(bool)
    npz_path = man["inputs"]["npz"]
    z = np.load(npz_path)
    chk, st = {}, {}
    key = ["fg_i", "fg_j", "fg_k"]

    V = (X[X.frag_status != "outside_fragment"].sort_values(key).reset_index(drop=True)
         [key + ["frag_status", "state5", "observed", "completeness", "surface_type",
                 "n_face_cavity", "n_face_image_boundary", "has_selected_and_excluded_faces"]]
         .rename(columns={"frag_status": "diag_frag_status", "state5": "diag_state5",
                          "observed": "diag_observed", "completeness": "diag_completeness",
                          "surface_type": "diag_surface_type"}))
    V["voxel_id"] = np.arange(len(V))
    V[["roi_i", "roi_j", "roi_k"]] = V[key].to_numpy() - roi_lo
    occ = np.zeros(roi_shape, bool)
    occ[V.roi_i, V.roi_j, V.roi_k] = True
    fixed_ids_before = V[key].copy()

    F = Fc.merge(V[key + ["voxel_id"]], on=key, how="inner")
    F = F.rename(columns={"v0": "c0", "v1": "c1", "v2": "c2", "v3": "c3"})
    FV = (F.melt(id_vars=["voxel_id", "face_id"], value_vars=["c0", "c1", "c2", "c3"], value_name="corner_id")
          .drop(columns="variable"))
    PV = FV.drop_duplicates(["voxel_id", "corner_id"])[["voxel_id", "corner_id"]]

    corner_ids = np.sort(PV.corner_id.unique())
    P = pd.DataFrame(dict(point_id=np.arange(len(corner_ids)), corner_id=corner_ids))
    cij = np.stack(np.unravel_index(corner_ids, cshape), 1)
    P[["ci", "cj", "ck"]] = cij
    P[["x", "y", "z"]] = cij * zooms
    P["was_in_original_fragment"] = P.corner_id.isin(P0.vid)
    P["is_added_point"] = ~P.was_in_original_fragment
    cid2pid = pd.Series(P.point_id.to_numpy(), index=P.corner_id.to_numpy())
    PV["point_id"] = cid2pid.reindex(PV.corner_id).to_numpy()
    FV["point_id"] = cid2pid.reindex(FV.corner_id).to_numpy()

    L = pd.DataFrame(dict(gid=z["global_id"].astype(np.int64), label=z["label"].astype(int)))
    if not P0.gid.is_unique:
        raise SystemExit("duplicated Global_ID in the fragment point table")
    frag_label = L.gid.map(P0.set_index("gid").label_point_src)
    if int(frag_label.notna().sum()) != len(P0):
        raise SystemExit("fragment points missing from the map npz")
    changed = frag_label.notna() & (frag_label != L.label)
    st["labels_taken_from_fragment_file_over_map"] = dict(
        n=int(changed.sum()), n_to_aneurysm=int((changed & (frag_label > 0)).sum()))
    L["label"] = frag_label.fillna(L.label).astype(int)
    rc = np.round(z["raw_xyz"] / zooms).astype(np.int64)
    L["corner_id"] = (rc[:, 0] * cshape[1] + rc[:, 1]) * cshape[2] + rc[:, 2]
    L[["rx", "ry", "rz"]] = z["raw_xyz"]
    L = L[L.corner_id.isin(corner_ids)]
    agg = L.groupby("corner_id").agg(n_gid=("gid", "size"), gid_first=("gid", "first"),
                                     gids=("gid", lambda s: ";".join(map(str, s))),
                                     lab_min=("label", "min"), lab_max=("label", "max"),
                                     rx=("rx", "first"), ry=("ry", "first"), rz=("rz", "first"))
    P = P.merge(agg, left_on="corner_id", right_index=True, how="left")
    P["n_gid"] = P.n_gid.fillna(0).astype(int)
    vstat = Vd.set_index("vid").status
    nogid = P.corner_id.map(vstat).map({"unlabeled_deleted_or_other": "no_global_id_deleted_or_other",
                                        "unlabeled_clean_removed": "no_global_id_clean_removed"}).fillna("no_global_id_unknown")
    P["mapping_status"] = np.select(
        [P.n_gid == 1, (P.n_gid > 1) & (P.lab_min == P.lab_max), P.n_gid > 1],
        ["mapped", "collision_same_label", "collision_conflicting_labels"], "")
    P.loc[P.n_gid == 0, "mapping_status"] = nogid[P.n_gid == 0]
    P["global_id"] = np.where(P.n_gid == 1, P.gid_first, -1).astype(np.int64)
    P["label_valid"] = P.mapping_status.isin(["mapped", "collision_same_label"])
    P["semantic_label"] = np.where(P.label_valid, P.lab_min, -1).astype(np.int8)

    lab = P.set_index("point_id")
    e = PV.assign(lv=lab.label_valid.reindex(PV.point_id).to_numpy(),
                  sl=lab.semantic_label.reindex(PV.point_id).to_numpy())
    cnt = e.groupby("voxel_id").agg(n_required=("point_id", "size"), n_labeled=("lv", "sum"),
                                    n_aneurysm=("sl", lambda s: int((s == 1).sum())),
                                    n_vessel=("sl", lambda s: int((s == 0).sum())))
    V = V.merge(cnt, left_on="voxel_id", right_index=True)
    V["n_missing"] = V.n_required - V.n_labeled
    # Aneurysm if any point is aneurysm
    V["semantic_label"] = np.where(V.n_aneurysm > 0, 2,
                                   np.where((V.n_missing == 0) & (V.n_vessel == V.n_required), 1, -1)).astype(np.int8)
    V["rule"] = np.select([V.n_aneurysm > 0, V.semantic_label == 1, V.n_labeled == 0],
                          ["A_any_aneurysm", "B_all_vessel_complete", "D_no_valid_label"], "C_partial_no_aneurysm")
    V["label_mixed"] = (V.n_aneurysm > 0) & (V.n_vessel > 0)
    V["label_missing"] = V.n_missing > 0
    V["cut_boundary"] = V.diag_frag_status == "cut_boundary"
    V["eval_mask"] = V.semantic_label > 0
    V["exclusion_reason"] = np.where(V.eval_mask, "", V.rule)
    V["n_special_faces"] = V.voxel_id.map(F[F.bg_type != "exterior"].groupby("voxel_id").size()).fillna(0).astype(int)
    mc = PV.merge(P[["point_id", "mapping_status"]], on="point_id")
    mc = mc[~mc.mapping_status.isin(["mapped", "collision_same_label"])]
    V["missing_causes"] = V.voxel_id.map(mc.groupby("voxel_id").mapping_status.agg(
        lambda s: ";".join(f"{k}:{v}" for k, v in s.value_counts().items()))).fillna("")
    V["point_ids"] = V.voxel_id.map(PV.groupby("voxel_id").point_id.agg(lambda s: ";".join(map(str, sorted(s)))))
    V["face_ids"] = V.voxel_id.map(F.groupby("voxel_id").face_id.agg(lambda s: ";".join(map(str, sorted(s)))))
    P["voxel_ids"] = P.point_id.map(PV.groupby("point_id").voxel_id.agg(lambda s: ";".join(map(str, sorted(s)))))
    P["n_voxels"] = P.point_id.map(PV.groupby("point_id").size())

    dx = np.abs(P[["rx", "ry", "rz"]].to_numpy() - P[["x", "y", "z"]].to_numpy()).max(1)
    has = P.n_gid.to_numpy() > 0
    chk["1_coords_raw_grid"] = dict(
        points_on_raw_mesh_vertices=pct(P.corner_id.isin(Vd.loc[Vd.in_mesh.astype(bool), "vid"]).sum(), len(P)),
        raw_xyz_npz_equals_grid=pct((dx[has] < 1e-4).sum(), has.sum()),
        max_abs_diff_mm=float(dx[has].max()) if has.any() else None)
    chk["2_every_point_on_selected_exposed_face"] = pct((P.n_voxels > 0).sum(), len(P))
    chk["3_every_selected_face_corner_present"] = pct(FV.point_id.notna().sum(), len(FV))
    chk["3b_faces_exist_in_raw_mesh_no_crop_faces"] = pct(F.face_in_mesh.astype(bool).sum(), len(F))
    chk["4_no_duplicate_corner"] = bool(P.corner_id.is_unique)
    o = P[P.was_in_original_fragment].merge(P0[["vid", "label_point_src"]], left_on="corner_id", right_on="vid")
    chk["5_original_fragment_labels_reproduced"] = pct((o.semantic_label == o.label_point_src).sum(), len(P0))
    chk["5b_original_fragment_points_all_in_final"] = pct(P.was_in_original_fragment.sum(), len(P0))
    Ad = P[P.is_added_point]
    chk["6_added_points"] = dict(n=int(len(Ad)), label_valid=int(Ad.label_valid.sum()),
                                 status=Ad.mapping_status.value_counts().to_dict())
    chk["6b_collisions_all_points"] = int((P.n_gid > 1).sum())
    chk["7_voxel_set_not_expanded"] = dict(
        equals_diag_any_fragment_corner=bool(np.array_equal(occ, occ_diag)),
        voxel_ids_unchanged_after_point_build=bool(fixed_ids_before.equals(V.sort_values("voxel_id")[key].reset_index(drop=True))),
        n=int(len(V)))
    chk["8_no_label_in_input"] = dict(voxel_input_values=sorted(np.unique(occ.astype(np.uint8)).tolist()),
                                      voxel_input_equals_fixed_set=bool(occ.sum() == len(V)),
                                      point_input_fields=["point_id", "raw_xyz", "corner_ijk", "corner_id"])
    pred = P.loc[P.label_valid, ["corner_id", "semantic_label"]].rename(columns={"corner_id": "vid", "semantic_label": "pred"})
    G, cov = em.vertices_to_voxels(PV.rename(columns={"corner_id": "vid"}), pred)
    Gv = G.set_index("voxel_id").voxel_pred.reindex(V.voxel_id).to_numpy()
    chk["9_gt_as_prediction_reproduces_voxel_truth"] = dict(
        all_voxels=pct((Gv == V.semantic_label.to_numpy()).sum(), len(V)),
        eval_voxels=pct((Gv[V.eval_mask] == V.semantic_label[V.eval_mask]).sum(), int(V.eval_mask.sum())),
        coverage=cov, note="implementation consistency only - not model performance, not label accuracy")
    try:
        em.check_coverage(cov)
        chk["9_gt_as_prediction_reproduces_voxel_truth"]["coverage_check"] = "pass"
    except ValueError as ex:
        chk["9_gt_as_prediction_reproduces_voxel_truth"]["coverage_check"] = f"raised as designed: {ex}"

    n = len(V)
    st["voxel_input"] = dict(n=n, diag_candidates=int(occ_diag.sum()), by_diag_status=V.diag_frag_status.value_counts().to_dict())
    st["points"] = dict(original_fragment=int(len(P0)), final=int(len(P)), added=int(P.is_added_point.sum()),
                        label_valid=int(P.label_valid.sum()), label_invalid=int((~P.label_valid).sum()),
                        mapping_status=P.mapping_status.value_counts().to_dict(),
                        semantic_label={str(k): int(v) for k, v in P.semantic_label.value_counts().sort_index().items()})
    st["voxel_labels"] = {str(k): pct(v, n) for k, v in V.semantic_label.value_counts().sort_index().items()}
    st["voxel_rules"] = {k: pct(v, n) for k, v in V.rule.value_counts().items()}
    st["eval_voxels"] = pct(V.eval_mask.sum(), n)
    st["exclusions"] = V.loc[~V.eval_mask, "exclusion_reason"].value_counts().to_dict()
    st["diag_state5_x_final_label"] = V.groupby(["diag_state5", "semantic_label"]).size().rename("n").reset_index().to_dict("records")
    pm = V[V.diag_state5 == "3_mixed"]
    st["diag_mixed"] = dict(n=int(len(pm)), now={str(k): int(v) for k, v in pm.semantic_label.value_counts().items()})
    pp = V[V.diag_state5 == "4_partial_missing"]
    st["diag_partial_missing"] = dict(n=int(len(pp)), resolved_now_complete=int((pp.n_missing == 0).sum()),
                                      still_missing=int((pp.n_missing > 0).sum()),
                                      now={str(k): int(v) for k, v in pp.semantic_label.value_counts().items()},
                                      still_missing_causes=pp.loc[pp.n_missing > 0, "missing_causes"].value_counts().to_dict())
    st["voxels_still_missing"] = dict(n=int(V.label_missing.sum()),
                                      by_label={str(k): int(v) for k, v in V[V.label_missing].semantic_label.value_counts().items()},
                                      causes=V.loc[V.label_missing, "missing_causes"].value_counts().to_dict())
    st["aneurysm_voxels_with_missing_points"] = pct(((V.semantic_label == 2) & V.label_missing).sum(), (V.semantic_label == 2).sum())
    st["points_per_voxel"] = {str(k): int(v) for k, v in V.n_required.value_counts().sort_index().items()}
    st["voxels_per_point"] = {str(k): int(v) for k, v in P.n_voxels.value_counts().sort_index().items()}
    st["aneurysm_voxels_by_n_aneurysm_points"] = {str(k): int(v) for k, v in V[V.semantic_label == 2].n_aneurysm.value_counts().sort_index().items()}
    ves_on_aneu = PV.merge(V[["voxel_id", "semantic_label"]], on="voxel_id").merge(
        P[["point_id", "semantic_label"]].rename(columns={"semantic_label": "pl"}), on="point_id")
    ves_on_aneu = np.sort(ves_on_aneu[(ves_on_aneu.semantic_label == 2) & (ves_on_aneu.pl == 0)].point_id.unique())
    st["vessel_points_on_aneurysm_voxels"] = int(len(ves_on_aneu))
    st["special_faces"] = F.bg_type.value_counts().to_dict()

    def grid(col, dtype, fill=0):
        a = np.full(roi_shape, fill, dtype)
        a[V.roi_i, V.roi_j, V.roi_k] = V[col].to_numpy()
        return a

    np.savez_compressed(os.path.join(out, "voxel_input.npz"),
                        occupancy=occ.astype(np.uint8), roi_offset=roi_lo, roi_shape=np.array(roi_shape), zooms=zooms)
    np.savez_compressed(os.path.join(out, "voxel_labels.npz"),
                        semantic_label=grid("semantic_label", np.int8),
                        eval_mask=grid("eval_mask", np.uint8), label_missing=grid("label_missing", np.uint8),
                        label_mixed=grid("label_mixed", np.uint8), cut_boundary=grid("cut_boundary", np.uint8),
                        n_required=grid("n_required", np.int16), n_labeled=grid("n_labeled", np.int16),
                        n_aneurysm=grid("n_aneurysm", np.int16), n_vessel=grid("n_vessel", np.int16),
                        n_special_faces=grid("n_special_faces", np.int16),
                        voxel_id=grid("voxel_id", np.int32, -1), roi_offset=roi_lo)
    np.savez_compressed(os.path.join(out, "point_input.npz"),
                        point_id=P.point_id.to_numpy(), raw_xyz=P[["x", "y", "z"]].to_numpy(),
                        corner_ijk=P[["ci", "cj", "ck"]].to_numpy(), corner_id=P.corner_id.to_numpy())
    np.savez_compressed(os.path.join(out, "point_labels.npz"),
                        point_id=P.point_id.to_numpy(), semantic_label=P.semantic_label.to_numpy(),
                        label_valid=P.label_valid.to_numpy(), global_id=P.global_id.to_numpy(),
                        mapping_status=P.mapping_status.map(MAP_STATUS).to_numpy().astype(np.int8),
                        n_global_id=P.n_gid.to_numpy(),
                        was_in_original_fragment=P.was_in_original_fragment.to_numpy(),
                        is_added_point=P.is_added_point.to_numpy())
    vp_ptr, vp_idx = csr(PV.voxel_id, PV.point_id, len(V))
    pv_ptr, pv_idx = csr(PV.point_id, PV.voxel_id, len(P))
    np.savez_compressed(os.path.join(out, "mapping.npz"),
                        voxel_id=V.voxel_id.to_numpy(), voxel_ijk=V[key].to_numpy(),
                        voxel_roi_ijk=V[["roi_i", "roi_j", "roi_k"]].to_numpy(), roi_offset=roi_lo,
                        voxel_point_ptr=vp_ptr, voxel_point_idx=vp_idx,
                        point_voxel_ptr=pv_ptr, point_voxel_idx=pv_idx,
                        face_id=F.face_id.to_numpy(), face_voxel_id=F.voxel_id.to_numpy(),
                        face_point_ids=np.stack([cid2pid.reindex(F[c]).to_numpy() for c in ("c0", "c1", "c2", "c3")], 1))
    T = os.path.join(out, "tables")
    P.drop(columns=["lab_min", "lab_max", "gid_first"]).rename(columns={"x": "raw_x", "y": "raw_y", "z": "raw_z",
                                                                        "rx": "npz_raw_x", "ry": "npz_raw_y", "rz": "npz_raw_z",
                                                                        "gids": "global_ids_all"}).to_csv(os.path.join(T, "points.csv"), index=False)
    V.to_csv(os.path.join(T, "voxels.csv"), index=False)
    PV[["voxel_id", "point_id", "corner_id"]].to_csv(os.path.join(T, "voxel_point.csv"), index=False)
    FV.to_csv(os.path.join(T, "voxel_face_point.csv"), index=False)
    F[["face_id", "voxel_id", "axis", "plane", "u0", "bg_type", "n_tri", "c0", "c1", "c2", "c3"]].to_csv(
        os.path.join(T, "faces.csv"), index=False)
    for name, sel in (("original_fragment", P.was_in_original_fragment), ("final", pd.Series(True, index=P.index)),
                      ("added", P.is_added_point), ("unlabeled_or_conflict", ~P.label_valid)):
        P.loc[sel, ["point_id", "corner_id", "x", "y", "z", "global_id", "semantic_label", "mapping_status"]].to_csv(
            os.path.join(T, f"pointset_{name}.csv"), index=False)

    S = os.path.join(out, "stl")
    files = {}

    def vstl(name, sel, what, look):
        m = np.zeros(roi_shape, bool)
        vv = V[np.asarray(sel)]
        m[vv.roi_i, vv.roi_j, vv.roi_k] = True
        files[name] = dict(voxels=int(m.sum()), triangles=write_voxels_stl(os.path.join(S, name), m, roi_lo, zooms, name),
                           what=what, look=look)

    sl = V.semantic_label
    vstl("V1_final_voxel_fragment.stl", np.ones(n, bool), "fixed voxel input (all)", "same shape as diagnostic A2")
    vstl("V2_aneurysm_pure.stl", (sl == 2) & (V.n_vessel == 0), "aneurysm voxels with no vessel point", "dome")
    vstl("V3_aneurysm_from_mixed.stl", (sl == 2) & (V.n_vessel > 0), "mixed -> aneurysm by rule A",
         "one-voxel band along the neck; point and voxel labels differ here")
    vstl("V4_aneurysm_final.stl", sl == 2, "all aneurysm voxels (V2+V3)", "V2 widened by one voxel toward the neck")
    vstl("V5_vessel_final.stl", sl == 1, "parent-vessel voxels (rule B)", "")
    vstl("V6_ignore.stl", sl == -1, "undetermined (rules C/D)", "empty if every voxel is decided")
    vstl("V7_diag_cut_boundary.stl", V.cut_boundary, "diagnostic cut-boundary voxels (comparison only)",
         "fragment end rings; overlap with V4 = cut through the aneurysm")
    xyz = P[["x", "y", "z"]].to_numpy()
    slp = P.semantic_label.to_numpy()
    col = np.tile(np.array([[160, 160, 160]]), (len(P), 1))
    col[slp == 1] = [220, 40, 40]
    col[slp == 0] = [40, 90, 220]
    files["P1_final_points_by_manual_label.ply"] = dict(points=write_ply_rgb(os.path.join(S, "P1_final_points_by_manual_label.ply"), xyz, col),
                                                        what="all final points; red aneurysm(1), blue vessel(0), grey no valid label")
    a = P.is_added_point.to_numpy()
    files["P2_added_points.ply"] = dict(points=write_ply_rgb(os.path.join(S, "P2_added_points.ply"), xyz[a], col[a]),
                                        what="points added by the reconstruction (label colours)")
    u = ~P.label_valid.to_numpy()
    files["P3_unlabeled_or_conflict_points.ply"] = dict(
        points=write_ply_rgb(os.path.join(S, "P3_unlabeled_or_conflict_points.ply"), xyz[u], np.tile([[250, 200, 0]], (int(u.sum()), 1))),
        what="points with no valid manual label (yellow)")
    va = P.point_id.isin(ves_on_aneu).to_numpy()
    files["P4_vessel_points_on_aneurysm_voxels.ply"] = dict(
        points=write_ply_rgb(os.path.join(S, "P4_vessel_points_on_aneurysm_voxels.ply"), xyz[va], col[va]),
        what="vessel-labelled points attached to aneurysm voxels (expected under rule A; labels NOT changed)")

    idx_path = os.path.join(OUT_ROOT, args.diag_run, "fragment_index.csv")
    split = man["inputs"]["fragment"].split("/")[0]
    manifest = dict(
        policy=POLICY, schema=SCHEMA, run_id=args.run_id, created=dt.datetime.now().isoformat(timespec="seconds"),
        ids=dict(patient_id=man["case"][:9], scan=man["inputs"].get("mesh_stem", man["case"]), case=man["case"],
                 fragment=man["inputs"]["fragment"], frag_dir=args.frag_dir,
                 split=split, split_note="existing patient-level internal train/test split; no new split created"),
        inputs=dict(diagnostic_dir=dg, diagnostic_manifest_md5=md5(os.path.join(dg, "manifest.json")),
                    fragment_index=idx_path if os.path.exists(idx_path) else None,
                    raw_stl=man["inputs"]["raw_stl"], nifti=man["inputs"]["nifti"], fragment=man["inputs"]["fragment"],
                    npz=man["inputs"]["npz"], md5=dict(man.get("input_md5", {}), npz_now=md5(npz_path))),
        verification=dict(
            this_run=["checks.json: coordinates, face coverage, dedup, label reproduction, no expansion, no label in input, "
                      "GT-as-prediction"],
            diagnostic_run_same_session=["raw-mesh faces == full-mask fg/bg faces (build_case stats.json faces)",
                                         "fragment Global_ID -> npz -> raw corner -> raw mesh vertex -> mixed 8-neighbour"],
            earlier_reports=dict(pairing_audit=man["inputs"]["pairing_audit"]["csv"],
                                 check=man["inputs"]["pairing_audit"]["check"],
                                 map_report=man["inputs"]["report_map"]["path"],
                                 note="point_to_voxel_map PASS / reproduction / displacement numbers are report values, not re-derived here")),
        conventions=dict(frame=conv["frame"], zooms_mm=zooms.tolist(), voxel_box=conv["voxel_box"],
                         corner_id=conv["vertex_id"], roi_offset=roi_lo.tolist(), roi_shape=list(roi_shape),
                         roi_local="roi_ijk = voxel_ijk - roi_offset", raw_xyz="corner_ijk * zooms (mm), no normalisation, "
                         "no axis change; equals the point_to_voxel_map raw_xyz where a Global_ID exists"),
        surface_policy=SPECIAL_FACE_POLICY,
        label_policy=dict(
            point="manual label kept: 0 parent vessel, 1 aneurysm, -1 no valid label (label_valid False)",
            voxel="A any valid aneurysm point in P(v) -> 2; B all points labeled and vessel -> 1; C no aneurysm, some "
                  "missing -> -1; D no valid label -> -1. No majority / threshold / soft target.",
            voxel_encoding="0 background (not in set - NOT anatomical background; use eval_mask), 1 vessel, 2 aneurysm, -1 ignore",
            direction="manual point label -> voxel label only; no voxel->point->voxel propagation",
            point_to_voxel_class=em.POINT_TO_VOXEL,
            mapping_status_codes=MAP_STATUS,
            normals="not included; if added later, raw-mesh normals must be computed on the raw mesh - "
                    "smoothed-mesh normals must not be attached to raw coordinates"),
        outputs=dict(dir=out,
                     files=["voxel_input.npz", "voxel_labels.npz", "point_input.npz", "point_labels.npz", "mapping.npz",
                            "checks.json", "stats.json", "tables/*.csv", "stl/*"],
                     stl_ply=files),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__),
    )
    dflt = lambda o: o.item() if hasattr(o, "item") else str(o)
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2, ensure_ascii=False, default=dflt)
    json.dump(chk, open(os.path.join(out, "checks.json"), "w"), indent=2, ensure_ascii=False, default=dflt)
    json.dump(st, open(os.path.join(out, "stats.json"), "w"), indent=2, ensure_ascii=False, default=dflt)
    ok = (chk["1_coords_raw_grid"]["points_on_raw_mesh_vertices"]["pct"] == 100
          and chk["2_every_point_on_selected_exposed_face"]["pct"] == 100
          and chk["3_every_selected_face_corner_present"]["pct"] == 100
          and chk["3b_faces_exist_in_raw_mesh_no_crop_faces"]["pct"] == 100
          and chk["4_no_duplicate_corner"]
          and chk["5_original_fragment_labels_reproduced"]["pct"] == 100
          and chk["7_voxel_set_not_expanded"]["equals_diag_any_fragment_corner"]
          and chk["9_gt_as_prediction_reproduces_voxel_truth"]["all_voxels"]["pct"] == 100)
    json.dump(dict(status="OK" if ok else "CHECK_FAILED", policy=POLICY, schema=SCHEMA),
              open(os.path.join(out, "status.json"), "w"))
    print(json.dumps(dict(checks=chk, stats=st), indent=1, ensure_ascii=False, default=dflt))


if __name__ == "__main__":
    main()
