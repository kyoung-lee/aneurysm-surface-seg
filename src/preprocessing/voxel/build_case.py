import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import scipy
import trimesh
from scipy import ndimage

from preprocessing.voxel.voxel_io import voxel_set_faces, write_ply_points, write_stl, write_voxels_stl

CA = INTERNAL_ROOT = MAP_DIR = AUDIT_DIR = OUT_ROOT = None

ROI_MARGIN_MM = 2.0
GRID_TOL = 1e-3
XYZ_TOL = 1e-5


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def stl_corners(path):
    buf = np.fromfile(path, dtype=np.uint8, offset=84)
    n = len(buf) // 50
    return buf[:n * 50].reshape(n, 50)[:, 12:48].copy().view(np.float32).reshape(n, 3, 3)


def face_key(a, p, u0, v0, D):
    return ((np.int64(a) * D + p) * D + u0) * D + v0


def vid_of(c, cshape):
    c = np.asarray(c, np.int64)
    return (c[..., 0] * cshape[1] + c[..., 1]) * cshape[2] + c[..., 2]


def resolve_inputs(case, fragment):
    rep = json.load(open(os.path.join(MAP_DIR, "reports", f"{case}.json")))
    if rep.get("status") != "PASS":
        raise SystemExit(f"point_to_voxel_map report not PASS: {rep.get('reason')}")
    raw_rel = rep["stages"]["raw_stl"]
    raw_dir = os.path.dirname(raw_rel)
    session = raw_rel[:4]
    audit_csv = os.path.join(AUDIT_DIR, f"mesh_nifti_pairing_{session}.csv")
    mesh_stem = os.path.splitext(os.path.basename(raw_rel))[0]
    au = pd.read_csv(audit_csv, dtype={"case": str})
    au = au[(au.case == mesh_stem) & (au.mesh == raw_dir)]
    ok = au[au.consistent]
    if len(ok) != 1:
        raise SystemExit(f"latest pairing audit gives {len(ok)} consistent NIfTI for {raw_dir}/{mesh_stem}")
    nii_rel = os.path.join(ok.nifti.iloc[0], f"{mesh_stem}.nii.gz")
    inputs = dict(
        case=case, session=session, mesh_stem=mesh_stem,
        raw_stl=raw_rel, nifti=nii_rel,
        nifti_in_map_report=rep["stages"]["nifti"],
        nifti_report_agrees_with_audit=os.path.dirname(rep["stages"]["nifti"]) == ok.nifti.iloc[0],
        fragment=fragment, npz=os.path.join(MAP_DIR, "maps", f"{case}.npz"),
        pairing_audit=dict(csv=audit_csv,
                           check="every raw-mesh vertex sits on a voxel corner whose 8 neighbours are mixed "
                                 "(1..7 foreground); consistent = zero corners with 0 or 8 foreground",
                           candidates_tested=au[["nifti", "n_zero", "n_eight", "consistent"]].to_dict("records")),
        report_map=dict(path=os.path.join(MAP_DIR, "reports", f"{case}.json"), status=rep["status"],
                        geometry=rep["stages"]["geometry"], voxel=rep["stages"]["voxel"],
                        note="values from the point_to_voxel_map report, not re-verified here unless stated in stats"),
    )
    return inputs


def mesh_vs_mask(tri_xyz, fg, zooms):
    shape = np.array(fg.shape)
    D = int(shape.max()) + 2
    c = tri_xyz.astype(np.float64) / zooms
    ci = np.round(c).astype(np.int64)
    res_max = float(np.abs(c - ci).max())

    same = np.stack([(ci[:, 0, a] == ci[:, 1, a]) & (ci[:, 1, a] == ci[:, 2, a]) for a in range(3)], 1)
    n_axes = same.sum(1)
    axis = np.argmax(same, 1)
    ok_tri = n_axes == 1
    uv = np.array([[1, 2], [0, 2], [0, 1]])
    U = np.take_along_axis(ci, uv[axis][:, None, 0:1].repeat(3, 1), 2)[..., 0]
    V = np.take_along_axis(ci, uv[axis][:, None, 1:2].repeat(3, 1), 2)[..., 0]
    unit = (U.max(1) - U.min(1) == 1) & (V.max(1) - V.min(1) == 1)
    ok_tri &= unit
    p = ci[np.arange(len(ci)), 0, axis]
    u0, v0 = U.min(1), V.min(1)
    bits = np.zeros(len(ci), np.int64)
    for n in range(3):
        bits |= 1 << ((U[:, n] - u0) * 2 + (V[:, n] - v0))
    tri_key = np.where(ok_tri, face_key(axis, p, u0, v0, D), -1)

    good = tri_key >= 0
    order = np.argsort(tri_key[good], kind="stable")
    ks, bs = tri_key[good][order], bits[good][order]
    uk, start, cnt = np.unique(ks, return_index=True, return_counts=True)
    g = pd.DataFrame(dict(n_tri=cnt, cover=np.bitwise_or.reduceat(bs, start)), index=uk)

    rows = []
    for a in range(3):
        pad = [(0, 0)] * 3
        pad[a] = (1, 1)
        fp = np.pad(fg, pad)
        lo = np.take(fp, np.arange(0, fp.shape[a] - 1), axis=a)
        hi = np.take(fp, np.arange(1, fp.shape[a]), axis=a)
        for fg_low, sel in ((True, lo & ~hi), (False, ~lo & hi)):
            idx = np.argwhere(sel)
            if len(idx) == 0:
                continue
            u, v = uv[a]
            pl = idx[:, a]
            fgv = idx.copy()
            fgv[:, a] = pl - 1 if fg_low else pl
            bgv = idx.copy()
            bgv[:, a] = pl if fg_low else pl - 1
            rows.append(pd.DataFrame(dict(
                key=face_key(a, pl, idx[:, u], idx[:, v], D), axis=a, plane=pl, u0=idx[:, u], v0=idx[:, v],
                fg_i=fgv[:, 0], fg_j=fgv[:, 1], fg_k=fgv[:, 2],
                bg_i=bgv[:, 0], bg_j=bgv[:, 1], bg_k=bgv[:, 2], outward_positive=fg_low)))
            del idx
        del fp, lo, hi
    mf = pd.concat(rows, ignore_index=True)
    mf = mf.merge(g, left_on="key", right_index=True, how="left")
    mf["n_tri"] = mf.n_tri.fillna(0).astype(int)
    mf["cover"] = mf.cover.fillna(0).astype(int)

    tri_n = np.cross(tri_xyz[:, 1] - tri_xyz[:, 0], tri_xyz[:, 2] - tri_xyz[:, 0]).astype(np.float64)
    sign = np.sign(tri_n[np.arange(len(tri_n)), axis])
    ori = pd.DataFrame(dict(key=tri_key[good], sign=sign[good])).merge(
        mf[["key", "outward_positive"]], on="key", how="inner")
    ori_ok = ((ori.sign > 0) == ori.outward_positive)

    mesh_keys = set(g.index)
    mask_keys = set(mf.key)
    stats = dict(
        n_triangles=int(len(tri_xyz)),
        corner_residual_max_voxel=res_max,
        triangles_axis_aligned_unit=int(ok_tri.sum()),
        triangles_other=int((~ok_tri).sum()),
        triangles_other_breakdown=dict(
            not_single_axis_plane=int((n_axes != 1).sum()),
            not_unit_square=int(((n_axes == 1) & ~unit).sum())),
        mesh_faces=int(len(mesh_keys)),
        mask_boundary_faces=int(len(mask_keys)),
        mask_faces_in_mesh=int(len(mask_keys & mesh_keys)),
        mask_faces_missing_in_mesh=int(len(mask_keys - mesh_keys)),
        mesh_faces_not_on_mask_boundary=int(len(mesh_keys - mask_keys)),
        faces_by_n_tri={int(k): int(v) for k, v in g.n_tri.value_counts().sort_index().items()},
        faces_2tri_full_cover=int(((g.n_tri == 2) & (g.cover == 15)).sum()),
        triangle_orientation_outward=int(ori_ok.sum()),
        triangle_orientation_inward=int((~ori_ok).sum()),
    )
    return mf, stats


def classify_bg(mf, fg):
    shape = np.array(fg.shape)
    filled = ndimage.binary_fill_holes(fg)
    cavity = filled & ~fg
    bg = mf[["bg_i", "bg_j", "bg_k"]].to_numpy()
    outside = np.any((bg < 0) | (bg >= shape), axis=1)
    inside = ~outside
    is_cav = np.zeros(len(mf), bool)
    b = bg[inside]
    is_cav[inside] = cavity[b[:, 0], b[:, 1], b[:, 2]]
    mf["bg_type"] = np.where(outside, "image_boundary", np.where(is_cav, "cavity", "exterior"))
    return dict(cavity_voxels=int(cavity.sum()),
                faces_by_bg_type=mf.bg_type.value_counts().to_dict(),
                bg_connectivity="6 (face) - scipy.ndimage.binary_fill_holes default",
                outside_volume_rule="outside the image volume is background; such faces are 'image_boundary'")


def fragment_to_corners(inputs, zooms, cshape, mesh_vids, fg):
    z = np.load(inputs["npz"])
    npz = pd.DataFrame(dict(gid=z["global_id"], label=z["label"].astype(int)))
    npz[["px", "py", "pz"]] = z["point_xyz"]
    npz[["rx", "ry", "rz"]] = z["raw_xyz"]
    npz[["ci", "cj", "ck"]] = z["voxel_ijk"]
    if not npz.gid.is_unique:
        raise SystemExit("npz global_id not unique")

    fr = pd.read_csv(os.path.join(INTERNAL_ROOT, inputs["fragment"]), sep=r"\s+", header=None,
                     names=["gid", "x", "y", "z", "nx", "ny", "nz", "label"])
    fr["gid"] = fr.gid.astype(np.int64)
    fr["label"] = fr.label.astype(int)
    j = fr.merge(npz, on="gid", how="left", suffixes=("", "_npz"), indicator=True)

    st = dict(fragment_points=int(len(fr)), fragment_gid_unique=bool(fr.gid.is_unique),
              gid_found_in_npz=int((j._merge == "both").sum()))
    j = j[j._merge == "both"].drop(columns="_merge")
    dxyz = np.abs(j[["x", "y", "z"]].to_numpy() - j[["px", "py", "pz"]].to_numpy()).max(1)
    st["fragment_xyz_equals_npz_point_xyz"] = int((dxyz < XYZ_TOL).sum())
    st["fragment_xyz_max_diff_mm"] = float(dxyz.max())
    st["fragment_label_equals_npz_label"] = int((j.label == j.label_npz).sum())

    raw = j[["rx", "ry", "rz"]].to_numpy()
    c = raw / zooms
    ci = np.round(c).astype(np.int64)
    st["raw_corner_residual_max_voxel"] = float(np.abs(c - ci).max())
    st["raw_corner_equals_npz_voxel_ijk"] = int((ci == j[["ci", "cj", "ck"]].to_numpy()).all(1).sum())
    j["vid"] = vid_of(ci, cshape)
    st["raw_corner_is_raw_mesh_vertex"] = int(np.isin(j.vid.to_numpy(), mesh_vids).sum())
    k = np.zeros(len(ci), int)
    for off in np.array(np.meshgrid([0, -1], [0, -1], [0, -1])).T.reshape(-1, 3):
        q = ci + off
        okq = np.all((q >= 0) & (q < np.array(fg.shape)), 1)
        hit = np.zeros(len(q), bool)
        hit[okq] = fg[q[okq, 0], q[okq, 1], q[okq, 2]]
        k += hit
    st["raw_corner_8nbr_mixed"] = int(((k > 0) & (k < 8)).sum())

    npz_c = np.round(npz[["rx", "ry", "rz"]].to_numpy() / zooms).astype(np.int64)
    npz["vid"] = vid_of(npz_c, cshape)
    cnt_all = npz.vid.value_counts()
    st["npz_corner_collisions_whole_case"] = int((cnt_all > 1).sum())
    cnt_fr = j.vid.value_counts()
    st["fragment_corner_collisions"] = int((cnt_fr > 1).sum())
    st["fragment_unique_corners"] = int(j.vid.nunique())
    return j, npz, st


def small_component_vids(raw_path, zooms, cshape, threshold=1000):
    m = trimesh.load_mesh(raw_path, process=True)
    comps = m.split(only_watertight=False)
    small = [cc for cc in comps if len(cc.faces) < threshold]
    if not small:
        return np.zeros(0, np.int64), len(comps), 0
    v = np.concatenate([cc.vertices for cc in small]) / zooms
    return np.unique(vid_of(np.round(v).astype(np.int64), cshape)), len(comps), len(small)


def build_tables(mf, frag, npz, fg, zooms, cshape, roi_lo, roi_hi, mesh_vids, small_vids):
    fgv = mf[["fg_i", "fg_j", "fg_k"]].to_numpy()
    in_roi = np.all((fgv >= roi_lo) & (fgv < roi_hi), 1)
    f = mf[in_roi].copy().reset_index(drop=True)
    f["face_id"] = np.arange(len(f))
    uvax = np.array([[1, 2], [0, 2], [0, 1]])
    corners = np.zeros((len(f), 4, 3), np.int64)
    for n, (du, dv) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        cc = np.zeros((len(f), 3), np.int64)
        cc[np.arange(len(f)), f.axis.to_numpy()] = f.plane.to_numpy()
        cc[np.arange(len(f)), uvax[f.axis.to_numpy(), 0]] = f.u0.to_numpy() + du
        cc[np.arange(len(f)), uvax[f.axis.to_numpy(), 1]] = f.v0.to_numpy() + dv
        corners[:, n] = cc
    fvid = vid_of(corners, cshape)
    for n in range(4):
        f[f"v{n}"] = fvid[:, n]

    vids = np.unique(fvid)
    V = pd.DataFrame(dict(vid=vids))
    ci = np.stack(np.unravel_index(vids, cshape), 1)
    V[["ci", "cj", "ck"]] = ci
    V[["x", "y", "z"]] = ci * zooms
    V["in_mesh"] = np.isin(vids, mesh_vids)
    V["in_small_component"] = np.isin(vids, small_vids)
    sub = npz[npz.vid.isin(vids)]
    ga = sub.groupby("vid").agg(n_gid_all=("gid", "size"), lab_min=("label", "min"), lab_max=("label", "max"))
    ga["labels_all"] = np.where(ga.lab_min == ga.lab_max, ga.lab_min.astype(str), "0;1")
    ga = ga.drop(columns=["lab_min", "lab_max"])
    gf = frag.groupby("vid").agg(n_gid_frag=("gid", "size"),
                                 gids_frag=("gid", lambda s: ";".join(map(str, s))),
                                 labels_frag=("label", lambda s: ";".join(map(str, sorted(set(s))))))
    V = V.merge(ga, left_on="vid", right_index=True, how="left").merge(gf, left_on="vid", right_index=True, how="left")
    V["n_gid_all"] = V.n_gid_all.fillna(0).astype(int)
    V["n_gid_frag"] = V.n_gid_frag.fillna(0).astype(int)
    V["in_fragment"] = V.n_gid_frag > 0
    V["in_labeled_cloud"] = V.n_gid_all > 0
    lf = V.labels_frag.fillna("")
    V["frag_label"] = np.where(lf == "0", 0, np.where(lf == "1", 1, np.where(lf == "", -1, -9)))
    V["status"] = np.select(
        [V.in_fragment, V.in_labeled_cloud, V.in_small_component, V.in_mesh],
        ["fragment", "labeled_outside_fragment", "unlabeled_clean_removed", "unlabeled_deleted_or_other"],
        "not_in_mesh")

    vin = V.set_index("vid").in_fragment
    nin = sum(vin.reindex(f[f"v{n}"]).to_numpy().astype(int) for n in range(4))
    f["n_frag_corners"] = nin
    f["face_in_mesh"] = f.n_tri > 0
    f["inclusion"] = np.select([~f.face_in_mesh, nin == 4, nin > 0], ["unmatched", "full", "partial"], "none")

    f["vox"] = list(zip(f.fg_i, f.fg_j, f.fg_k))
    long = f.melt(id_vars=["face_id", "fg_i", "fg_j", "fg_k"], value_vars=["v0", "v1", "v2", "v3"], value_name="vid")
    vox_v = long.drop_duplicates(["fg_i", "fg_j", "fg_k", "vid"]).merge(
        V[["vid", "status", "frag_label", "in_fragment", "in_labeled_cloud"]], on="vid", how="left")
    key = ["fg_i", "fg_j", "fg_k"]
    agg_v = vox_v.groupby(key).agg(
        n_req=("vid", "size"),
        n_in_frag=("in_fragment", "sum"),
        n_vessel=("frag_label", lambda s: int((s == 0).sum())),
        n_aneu=("frag_label", lambda s: int((s == 1).sum())),
        n_conflict=("frag_label", lambda s: int((s == -9).sum())),
        n_out_frag_labeled=("status", lambda s: int((s == "labeled_outside_fragment").sum())),
        n_unlab_clean=("status", lambda s: int((s == "unlabeled_clean_removed").sum())),
        n_unlab_other=("status", lambda s: int((s == "unlabeled_deleted_or_other").sum())),
        vids=("vid", lambda s: ";".join(map(str, s))))
    agg_f = f.groupby(key).agg(
        n_faces=("face_id", "size"),
        face_ids=("face_id", lambda s: ";".join(map(str, s))),
        n_face_full=("inclusion", lambda s: int((s == "full").sum())),
        n_face_partial=("inclusion", lambda s: int((s == "partial").sum())),
        n_face_none=("inclusion", lambda s: int((s == "none").sum())),
        n_face_unmatched=("inclusion", lambda s: int((s == "unmatched").sum())),
        n_face_exterior=("bg_type", lambda s: int((s == "exterior").sum())),
        n_face_cavity=("bg_type", lambda s: int((s == "cavity").sum())),
        n_face_image_boundary=("bg_type", lambda s: int((s == "image_boundary").sum())))
    X = agg_f.join(agg_v).reset_index()

    any_frag = X.n_in_frag > 0
    X["frag_status"] = np.select(
        [(X.n_face_full == X.n_faces), any_frag, ~any_frag],
        ["included_all_faces_full", "cut_boundary", "outside_fragment"], "other")
    X["has_selected_and_excluded_faces"] = (X.n_face_full > 0) & ((X.n_face_none + X.n_face_partial) > 0)

    n_lab = X.n_vessel + X.n_aneu
    X["n_labeled"] = n_lab
    X["observed"] = np.select([X.n_conflict > 0, (X.n_vessel > 0) & (X.n_aneu > 0), X.n_aneu > 0, X.n_vessel > 0],
                              ["conflict", "mixed", "aneurysm", "vessel"], "none")
    X["completeness"] = np.select([n_lab == X.n_req, n_lab > 0], ["complete", "partial"], "none")
    X["state5"] = np.select(
        [~any_frag,
         X.observed.isin(["mixed", "conflict"]),
         (X.observed == "vessel") & (X.completeness == "complete"),
         (X.observed == "aneurysm") & (X.completeness == "complete"),
         X.completeness == "partial"],
        ["not_in_fragment", "3_mixed", "1_vessel_complete", "2_aneurysm_complete", "4_partial_missing"],
        "5_no_label")
    X["aneurysm_related"] = X.n_aneu > 0
    X["surface_type"] = np.select([X.n_face_cavity > 0, X.n_face_image_boundary > 0], ["has_cavity_face", "has_image_boundary_face"], "exterior_only")
    return f.drop(columns="vox"), V, X


def pct(n, d):
    return dict(n=int(n), denom=int(d), pct=round(100.0 * n / d, 3) if d else None)


def summarize(X, V, f, frag):
    F = X[X.frag_status != "outside_fragment"]
    s = {}
    s["surface_voxels_in_roi"] = int(len(X))
    s["frag_status"] = {k: pct(v, len(X)) for k, v in X.frag_status.value_counts().items()}
    s["voxels_with_selected_and_excluded_faces"] = pct(X.has_selected_and_excluded_faces.sum(), len(F))
    s["face_inclusion_roi"] = {k: pct(v, len(f)) for k, v in f.inclusion.value_counts().items()}
    s["face_bg_type_roi"] = {k: pct(v, len(f)) for k, v in f.bg_type.value_counts().items()}
    s["fragment_voxels_label_state5"] = {k: pct(v, len(F)) for k, v in F.state5.value_counts().items()}
    s["fragment_voxels_observed_x_completeness"] = (
        F.groupby(["observed", "completeness"]).size().rename("n").reset_index().to_dict("records"))
    inc = F[F.frag_status == "included_all_faces_full"]
    s["included_voxels_label_state5"] = {k: pct(v, len(inc)) for k, v in inc.state5.value_counts().items()}
    A = F[F.aneurysm_related]
    s["aneurysm_related_voxels"] = dict(
        n=int(len(A)),
        state5={k: pct(v, len(A)) for k, v in A.state5.value_counts().items()},
        frag_status={k: pct(v, len(A)) for k, v in A.frag_status.value_counts().items()})
    miss = F[F.completeness != "complete"]
    s["missing_evidence_sources_in_fragment_voxels"] = dict(
        voxels=int(len(miss)),
        with_labeled_outside_fragment=int((miss.n_out_frag_labeled > 0).sum()),
        with_unlabeled_clean_removed=int((miss.n_unlab_clean > 0).sum()),
        with_unlabeled_deleted_or_other=int((miss.n_unlab_other > 0).sum()))
    s["mixed_voxels_location"] = dict(
        n=int(F.state5.eq("3_mixed").sum()),
        frag_status={k: int(v) for k, v in F[F.state5 == "3_mixed"].frag_status.value_counts().items()})
    s["vertex_status_roi"] = {k: pct(v, len(V)) for k, v in V.status.value_counts().items()}
    s["fragment_corners_in_roi_tables"] = pct(V.in_fragment.sum(), frag.vid.nunique())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--fragment", required=True, help="path under --internal_root, e.g. train/<file>.txt")
    ap.add_argument("--raw_root", required=True, help="raw meshes and NIfTI masks (see pair_mesh_nifti.py)")
    ap.add_argument("--internal_root", required=True, help="fragment root (train/, test/)")
    ap.add_argument("--map_dir", required=True, help="point_to_voxel_map.py output")
    ap.add_argument("--audit_dir", required=True, help="pair_mesh_nifti.py output")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--frag-dir", default=None,
                    help="output name under runs/<run_id>/frags/ (default: runs/<run_id>/<case>)")
    ap.add_argument("--run-id", default=dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--roi-margin-mm", type=float, default=ROI_MARGIN_MM)
    args = ap.parse_args()
    global CA, INTERNAL_ROOT, MAP_DIR, AUDIT_DIR, OUT_ROOT
    CA, INTERNAL_ROOT, MAP_DIR, AUDIT_DIR, OUT_ROOT = (args.raw_root, args.internal_root, args.map_dir,
                                                    args.audit_dir, args.out_root)

    out = (os.path.join(OUT_ROOT, args.run_id, "frags", args.frag_dir) if args.frag_dir
           else os.path.join(OUT_ROOT, args.run_id, args.case))
    if os.path.exists(out):
        raise SystemExit(f"output exists, refusing to overwrite: {out}")
    os.makedirs(os.path.join(out, "stl"))
    os.makedirs(os.path.join(out, "tables"))
    log = open(os.path.join(out, "log.txt"), "w")
    try:
        run(args, out, log)
    except BaseException as e:
        import traceback
        tb = traceback.format_exc()
        log.write(tb)
        log.close()
        json.dump(dict(status="FAIL", case=args.case, fragment=args.fragment,
                       error=f"{type(e).__name__}: {e}", traceback=tb[-2000:]),
                  open(os.path.join(out, "status.json"), "w"), indent=2, ensure_ascii=False)
        raise


def run(args, out, log):
    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")

    inputs = resolve_inputs(args.case, args.fragment)
    raw_path = os.path.join(CA, inputs["raw_stl"])
    nii_path = os.path.join(CA, inputs["nifti"])
    say("[0]", inputs["raw_stl"], "|", inputs["nifti"], "| report NIfTI agrees:", inputs["nifti_report_agrees_with_audit"])

    img = nib.load(nii_path)
    data = np.asanyarray(img.dataobj)
    fg = data > 0
    zooms = np.array(img.header.get_zooms()[:3], np.float64)
    shape = np.array(fg.shape)
    cshape = tuple(shape + 1)
    header = dict(shape=shape.tolist(), zooms=zooms.tolist(), dtype=str(data.dtype),
                  unique_values=[float(x) for x in np.unique(data)[:10]],
                  affine=np.round(img.affine, 6).tolist(), axcodes=list(nib.aff2axcodes(img.affine)),
                  qform_code=int(img.header["qform_code"]), sform_code=int(img.header["sform_code"]),
                  foreground_rule="value > 0", n_foreground=int(fg.sum()))
    del data

    tri = stl_corners(raw_path)
    mf, face_stats = mesh_vs_mask(tri, fg, zooms)
    bg_stats = classify_bg(mf, fg)
    say("[1] faces:", json.dumps(face_stats))
    say("[1] bg:", json.dumps(bg_stats))
    mesh_c = np.round(tri.reshape(-1, 3) / zooms).astype(np.int64)
    mesh_vids = np.unique(vid_of(mesh_c, cshape))
    small_vids, n_comp, n_small = small_component_vids(raw_path, zooms, cshape)

    frag, npz, pt_stats = fragment_to_corners(inputs, zooms, cshape, mesh_vids, fg)
    say("[2] points:", json.dumps(pt_stats))

    fc = frag[["vid"]].copy()
    fci = np.stack(np.unravel_index(fc.vid.to_numpy(), cshape), 1)
    margin = np.ceil(args.roi_margin_mm / zooms).astype(int)
    roi_lo = np.maximum(fci.min(0) - 1 - margin, 0)
    roi_hi = np.minimum(fci.max(0) + 1 + margin, shape)
    f, V, X = build_tables(mf, frag, npz, fg, zooms, cshape, roi_lo, roi_hi, mesh_vids, small_vids)
    S26 = np.ones((3, 3, 3), bool)
    fg_roi = fg[roi_lo[0]:roi_hi[0], roi_lo[1]:roi_hi[1], roi_lo[2]:roi_hi[2]]
    lab26, n_roi_comp = ndimage.label(fg_roi, structure=S26)
    q = X[["fg_i", "fg_j", "fg_k"]].to_numpy() - roi_lo
    X["roi_comp"] = lab26[q[:, 0], q[:, 1], q[:, 2]]
    frag_comps = set(X.loc[X.frag_status != "outside_fragment", "roi_comp"])
    X["outside_kind"] = np.where(X.frag_status != "outside_fragment", "",
                                 np.where(X.roi_comp.isin(frag_comps), "extension_connected_in_roi", "separate_in_roi"))

    def comps(sel):
        a = np.zeros(fg_roi.shape, bool)
        qq = X.loc[sel, ["fg_i", "fg_j", "fg_k"]].to_numpy() - roi_lo
        a[qq[:, 0], qq[:, 1], qq[:, 2]] = True
        return int(ndimage.label(a, structure=S26)[1])

    stats = summarize(X, V, f, frag)
    stats["mesh_components"] = dict(n=n_comp, n_small_lt_1000_faces=n_small)
    stats["roi_foreground_components_26"] = int(n_roi_comp)
    stats["outside_fragment_kind"] = {k: pct(v, int((X.frag_status == "outside_fragment").sum()))
                                      for k, v in X.loc[X.frag_status == "outside_fragment", "outside_kind"].value_counts().items()}
    stats["cut_boundary_components_26"] = comps(X.frag_status == "cut_boundary")
    stats["aneurysm_voxel_components_26"] = comps(X.aneurysm_related)
    say("[3] voxels:", len(X), "| frag status", X.frag_status.value_counts().to_dict())
    say("[4] state5 (fragment voxels):", stats["fragment_voxels_label_state5"])

    rs = tuple(roi_hi - roi_lo)

    def grid(sel, val=1, dtype=np.int8, fill=0):
        a = np.full(rs, fill, dtype)
        q = X.loc[sel, ["fg_i", "fg_j", "fg_k"]].to_numpy() - roi_lo
        a[q[:, 0], q[:, 1], q[:, 2]] = val if np.isscalar(val) else np.asarray(val)[sel.to_numpy()]
        return a

    all_sel = pd.Series(True, index=X.index)
    frag_any = X.frag_status != "outside_fragment"
    status_code = X.frag_status.map({"included_all_faces_full": 1, "cut_boundary": 2, "outside_fragment": 3}).to_numpy()
    state_code = X.state5.map({"1_vessel_complete": 1, "2_aneurysm_complete": 2, "3_mixed": 3,
                               "4_partial_missing": 4, "5_no_label": 5, "not_in_fragment": 0}).to_numpy()
    stype_code = X.surface_type.map({"exterior_only": 1, "has_image_boundary_face": 2, "has_cavity_face": 3}).to_numpy()
    fg_roi = fg[roi_lo[0]:roi_hi[0], roi_lo[1]:roi_hi[1], roi_lo[2]:roi_hi[2]]
    np.savez_compressed(
        os.path.join(out, "surface_voxel_roi.npz"),
        roi_offset=roi_lo, roi_shape=np.array(rs), zooms=zooms,
        input_occupancy_any_fragment_corner=grid(frag_any).astype(np.uint8),
        input_occupancy_all_faces_full=grid(X.frag_status == "included_all_faces_full").astype(np.uint8),
        full_mask_foreground=fg_roi.astype(np.uint8),
        surface_voxel_whole_mask=grid(all_sel).astype(np.uint8),
        fragment_status=grid(all_sel, status_code),
        surface_type=grid(all_sel, stype_code),
        n_required_vertices=grid(all_sel, X.n_req.to_numpy(), np.int16),
        n_vessel_vertices=grid(all_sel, X.n_vessel.to_numpy(), np.int16),
        n_aneurysm_vertices=grid(all_sel, X.n_aneu.to_numpy(), np.int16),
        n_labeled_vertices=grid(all_sel, X.n_labeled.to_numpy(), np.int16),
        label_state5=grid(all_sel, state_code),
        label_mixed=grid(X.state5 == "3_mixed").astype(np.uint8),
        label_valid_complete=grid(X.completeness == "complete").astype(np.uint8),
    )
    pts = frag[["gid", "rx", "ry", "rz", "vid", "label"]].rename(columns={"rx": "x", "ry": "y", "rz": "z", "label": "label_point_src"})
    pts["corner_collision"] = pts.vid.map(pts.vid.value_counts()) > 1
    pts.to_csv(os.path.join(out, "tables", "point_input_raw_corners.csv"), index=False)
    f.to_csv(os.path.join(out, "tables", "faces_roi.csv"), index=False)
    V.to_csv(os.path.join(out, "tables", "vertices_roi.csv"), index=False)
    X.to_csv(os.path.join(out, "tables", "voxels_roi.csv"), index=False)

    S = os.path.join(out, "stl")
    stl = {}

    def vstl(name, sel_series_or_arr, desc):
        m = sel_series_or_arr if isinstance(sel_series_or_arr, np.ndarray) else grid(sel_series_or_arr).astype(bool)
        n = write_voxels_stl(os.path.join(S, name), m.astype(bool), roi_lo, zooms, header=name)
        stl[name] = dict(triangles=n, voxels=int(m.sum()), what=desc)

    vstl("A1_roi_foreground_voxels.stl", fg_roi.astype(bool),
         "all foreground voxels of the FULL mask inside the ROI (faces on the ROI box are crop artefacts)")
    vstl("A2_fragment_surface_voxel_candidates.stl", frag_any,
         "surface voxels with >=1 exposed-face corner in the fragment")
    inside_tri = np.isin(vid_of(mesh_c.reshape(-1, 3, 3), cshape), frag.vid.unique()).all(1)
    stl["A0_raw_mesh_faces_of_fragment.stl"] = dict(
        triangles=write_stl(os.path.join(S, "A0_raw_mesh_faces_of_fragment.stl"), tri[inside_tri]),
        what="original raw-mesh triangles whose 3 corners are all fragment corners (no smoothing)")
    for lab, nm in ((0, "vessel"), (1, "aneurysm")):
        write_ply_points(os.path.join(S, f"A0_fragment_raw_corners_{nm}.ply"),
                         frag.loc[frag.label == lab, ["rx", "ry", "rz"]].to_numpy())
    vstl("B1_included_all_faces_full.stl", X.frag_status == "included_all_faces_full",
         "every exposed face of the voxel has all 4 corners in the fragment")
    vstl("B2_cut_boundary.stl", X.frag_status == "cut_boundary",
         "some but not all exposed faces/corners in the fragment")
    vstl("B3a_outside_extension_connected_in_roi.stl", X.outside_kind == "extension_connected_in_roi",
         "outside-fragment surface voxels 26-connected to the fragment inside the ROI (vessel continuation)")
    vstl("B3b_outside_separate_in_roi.stl", X.outside_kind == "separate_in_roi",
         "outside-fragment surface voxels NOT connected to the fragment inside the ROI (nearby vessel candidate)")
    vstl("B3_surface_outside_fragment.stl", X.frag_status == "outside_fragment",
         "ROI surface voxels with no fragment corner (nearby vessels / rest of the same vessel)")
    vstl("C1_vessel_complete.stl", X.state5 == "1_vessel_complete", "all required corners labeled, all vessel (0)")
    vstl("C2_aneurysm_complete.stl", X.state5 == "2_aneurysm_complete", "all required corners labeled, all aneurysm (1)")
    vstl("C3_mixed.stl", X.state5 == "3_mixed", "fragment corners of both classes on one voxel")
    vstl("C4_partial_missing.stl", X.state5 == "4_partial_missing", "single observed class, some required corners unlabeled")
    vstl("C5_no_label.stl", X.state5 == "5_no_label", "in fragment scope but no labeled corner")
    if (X.n_face_cavity > 0).any():
        vstl("S1_cavity_face_voxels.stl", X.n_face_cavity > 0, "voxels with a face on enclosed background")
    if (X.n_face_image_boundary > 0).any():
        vstl("S2_image_boundary_voxels.stl", X.n_face_image_boundary > 0, "voxels with a face on the image border")

    manifest = dict(
        run_id=args.run_id, case=args.case, created=dt.datetime.now().isoformat(timespec="seconds"),
        inputs=inputs,
        input_md5=dict(raw_stl=md5(raw_path), nifti=md5(nii_path),
                       fragment=md5(os.path.join(INTERNAL_ROOT, args.fragment)),
                       npz=md5(inputs["npz"])),
        nifti_header=header,
        conventions=dict(
            frame="raw-mesh local: xyz = corner_index * zooms (affine NOT applied)",
            voxel_box="voxel (i,j,k) = [i*sx,(i+1)*sx] x [j*sy,(j+1)*sy] x [k*sz,(k+1)*sz]",
            corner_touches_voxels="corner c touches voxels c-1 and c on each axis",
            vertex_id="linear index on the corner grid of shape (N+1): (ci*(Ny+1)+cj)*(Nz+1)+ck",
            vertex_identity="Global_ID (npz) -> raw corner; several Global_IDs may share one corner (recorded)",
            surface_voxel="foreground voxel with >=1 face-neighbour background (6-connectivity) in the FULL mask; "
                          "outside the volume counts as background (image_boundary)",
            roi="fragment corner bbox + touching voxels + margin; offset = roi_offset (global voxel index of [0,0,0])",
            roi_margin_mm=args.roi_margin_mm, roi_margin_vox=margin.tolist(),
            roi_offset=roi_lo.tolist(), roi_shape=list(rs),
            point_label="0 parent vessel, 1 aneurysm (source)",
            voxel_label="0 background, 1 parent vessel, 2 aneurysm, -1 ignore (NOT assigned in this run)",
            required_vertices="unique corners of the voxel's exposed (fg/bg) faces",
            stl_note="STL is for viewing only - labels/states live in tables and npz"),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, nibabel=nib.__version__, trimesh=trimesh.__version__),
        stl=stl,
    )
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    json.dump(dict(faces=face_stats, background=bg_stats, points=pt_stats, voxels=stats),
              open(os.path.join(out, "stats.json"), "w"), indent=2, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    F = X[X.frag_status != "outside_fragment"]
    json.dump(dict(status="OK", case=args.case, fragment=args.fragment,
                   mesh_equals_mask=bool(face_stats["mask_faces_missing_in_mesh"] == 0
                                         and face_stats["mesh_faces_not_on_mask_boundary"] == 0
                                         and face_stats["triangles_other"] == 0),
                   points_all_checks=bool(min(pt_stats[k] for k in (
                       "gid_found_in_npz", "fragment_xyz_equals_npz_point_xyz", "fragment_label_equals_npz_label",
                       "raw_corner_equals_npz_voxel_ijk", "raw_corner_is_raw_mesh_vertex", "raw_corner_8nbr_mixed"))
                                          == pt_stats["fragment_points"]),
                   n_fragment_voxels=int(len(F))),
              open(os.path.join(out, "status.json"), "w"), indent=2)
    say("saved:", out)
    log.close()


if __name__ == "__main__":
    main()
