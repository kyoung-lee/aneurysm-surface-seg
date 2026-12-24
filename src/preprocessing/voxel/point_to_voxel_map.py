import os
import sys
import json
import glob
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import trimesh
from scipy.spatial import cKDTree


CA = SMOOTH_ROOT = PC_ROOT = MAP_DIR = REPORT_DIR = None
CSV_GLOB = STL_GLOB = RAW_GLOB = NIFTI_GLOB = None


def configure(raw_root, smooth_root, pc_root, out_dir):
    global CA, SMOOTH_ROOT, PC_ROOT, MAP_DIR, REPORT_DIR, CSV_GLOB, STL_GLOB, RAW_GLOB, NIFTI_GLOB
    CA, SMOOTH_ROOT, PC_ROOT = Path(raw_root), Path(smooth_root), Path(pc_root)
    MAP_DIR, REPORT_DIR = Path(out_dir) / "maps", Path(out_dir) / "reports"
    CSV_GLOB = str(SMOOTH_ROOT / "Raw_Mesh_PointXYZ_Normal" / "*" / "*")
    STL_GLOB = str(SMOOTH_ROOT / "Raw_Mesh_With_Smoothing" / "*" / "*")
    RAW_GLOB = str(CA / "*" / "components_all")
    NIFTI_GLOB = str(CA / "*NIFTI*")


MATCH_TOL = 1e-4
REPRO_TOL = 1e-4
DISP_TOL = 2.0
GRID_TOL = 1e-3

CLEAN_THRESHOLD = 1000
SMOOTH_LAMB = 0.1
SMOOTH_ITER = 100


def stl_corners(path):
    buf = np.fromfile(str(path), dtype=np.uint8, offset=84)
    n = len(buf) // 50
    return buf[:n * 50].reshape(n, 50)[:, 12:48].copy().view(np.float32).reshape(n * 3, 3)


def xyz_key(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32)).view(
        [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]).ravel()


def unique_vertices(corners):
    k = xyz_key(corners)
    uniq, first, inv = np.unique(k, return_index=True, return_inverse=True)
    return corners[first], first, inv, uniq


def clean_and_smooth(raw_path):
    mesh = trimesh.load_mesh(str(raw_path))
    processed = mesh.copy()

    components = processed.split(only_watertight=False)
    kept = [c for c in components if len(c.faces) >= CLEAN_THRESHOLD]
    if kept:
        processed = trimesh.util.concatenate(kept)
        face_comp = np.concatenate(
            [np.full(len(c.faces), i, dtype=np.int32) for i, c in enumerate(kept)])
    else:
        processed = sorted(components, key=lambda m: len(m.faces), reverse=True)[0]
        face_comp = np.zeros(len(processed.faces), dtype=np.int32)

    pre = processed.vertices[processed.faces].reshape(-1, 3).astype(np.float32)
    trimesh.smoothing.filter_mut_dif_laplacian(
        processed, lamb=SMOOTH_LAMB, iterations=SMOOTH_ITER)
    post = processed.vertices[processed.faces].reshape(-1, 3).astype(np.float32)
    return pre, post, np.repeat(face_comp, 3)


def load_study_pc(case):
    df = pd.read_csv(PC_ROOT / f"{case}.txt", sep=r"\s+")
    return df


def candidate_files(pattern_dir, stem, ext):
    out = []
    for d in glob.glob(pattern_dir):
        out += glob.glob(os.path.join(d, "**", f"{stem}{ext}"), recursive=True)
        out += glob.glob(os.path.join(d, "**", f"{stem}_*{ext}"), recursive=True)
    return sorted(set(out))


def resolve_source_csv(pc_xyz, case, log):
    cands = candidate_files(CSV_GLOB, case, ".csv")
    log(f"  [A] {len(cands)} CSV candidates")
    hits = []
    for p in cands:
        try:
            csv = pd.read_csv(p).to_numpy()[:, :3].astype(np.float64)
        except Exception as e:
            log(f"      skip (unreadable) {p}: {e}")
            continue
        if len(csv) < len(pc_xyz):
            continue
        d, _ = cKDTree(csv).query(pc_xyz, k=1)
        n_ok = int((d < MATCH_TOL).sum())
        log(f"      {os.path.relpath(p, SMOOTH_ROOT)}  pts {len(csv)}  matched {n_ok}/{len(pc_xyz)}")
        if n_ok == len(pc_xyz):
            hits.append((p, csv))
    return hits


def resolve_smoothed_stl(csv_xyz, stem, log):
    cands = candidate_files(STL_GLOB, stem, ".stl")
    log(f"  [B] {len(cands)} smoothed STL candidates")
    hits = []
    kc = xyz_key(csv_xyz)
    for p in cands:
        corners = stl_corners(p)
        verts, first, inv, uniq = unique_vertices(corners)
        if len(verts) != len(csv_xyz):
            log(f"      {os.path.relpath(p, SMOOTH_ROOT)}  vertices {len(verts)} != CSV {len(csv_xyz)}")
            continue
        if np.array_equal(np.sort(uniq), np.sort(kc)):
            log(f"      {os.path.relpath(p, SMOOTH_ROOT)}  vertex set identical")
            hits.append((p, corners, verts, first, inv))
        else:
            log(f"      {os.path.relpath(p, SMOOTH_ROOT)}  same vertex count, different set")
    return hits


def resolve_raw_and_reproduce(sm_corners, stem, log):
    cands = candidate_files(RAW_GLOB, stem, ".stl")
    log(f"  [C] {len(cands)} raw mesh candidates")

    sm_v = np.unique(sm_corners, axis=0).astype(np.float64)
    sample = sm_v[:: max(1, len(sm_v) // 5000)]
    shortlist = []
    for p in cands:
        raw_v = np.unique(stl_corners(p), axis=0).astype(np.float64)
        if len(raw_v) < len(sm_v):
            continue
        d, _ = cKDTree(raw_v).query(sample, k=1)
        log(f"      {os.path.relpath(p, CA)}  vert {len(raw_v)}  sample max dist {d.max():.4f} mm")
        if d.max() <= DISP_TOL:
            shortlist.append(p)

    hits = []
    for p in shortlist:
        t0 = time.time()
        pre, post, corner_comp = clean_and_smooth(p)
        if len(post) != len(sm_corners):
            log(f"      [C1] {os.path.relpath(p, CA)} reproduced face-corners {len(post)}"
                f" != stored {len(sm_corners)}  ({time.time()-t0:.0f}s)")
            continue
        diff = np.abs(post.astype(np.float64) - sm_corners.astype(np.float64)).max()
        log(f"      [C1] {os.path.relpath(p, CA)} reproduction max coordinate difference {diff:.3e} mm"
            f"  ({time.time()-t0:.0f}s)")
        if diff <= REPRO_TOL:
            hits.append((p, pre, corner_comp))
    return hits


def build_map(sm_corners, pre_corners, corner_comp, verts, first, inv, log):
    n_v = len(verts)
    raw_of_vertex = pre_corners[first].astype(np.float64)

    order = np.argsort(inv, kind="stable")
    inv_sorted = inv[order]
    pre_sorted = pre_corners[order]
    bounds = np.searchsorted(inv_sorted, np.arange(n_v + 1))
    consistent = True
    for v in range(n_v):
        blk = pre_sorted[bounds[v]:bounds[v + 1]]
        if len(blk) > 1 and not np.all(blk == blk[0]):
            consistent = False
            break
    log(f"  [C2] face-corner consistency per vertex: {'OK' if consistent else 'FAIL'}")

    disp = np.linalg.norm(verts.astype(np.float64) - raw_of_vertex, axis=1)
    log(f"  [C2] smoothing displacement mm: median {np.median(disp):.4f}  p95 {np.percentile(disp,95):.4f}"
        f"  max {disp.max():.4f}  (limit {DISP_TOL})")

    comp_of_vertex = corner_comp[first]
    kr = xyz_key(raw_of_vertex)
    uniq_r, inv_r, cnt_r = np.unique(kr, return_inverse=True, return_counts=True)
    n_collision = int(n_v - len(uniq_r))
    unexplained = 0
    if n_collision:
        dup = np.where(cnt_r > 1)[0]
        order_r = np.argsort(inv_r, kind="stable")
        inv_r_sorted = inv_r[order_r]
        bnd = np.searchsorted(inv_r_sorted, np.arange(len(uniq_r) + 1))
        for u in dup:
            vs = order_r[bnd[u]:bnd[u + 1]]
            comps = comp_of_vertex[vs]
            if len(np.unique(comps)) != len(vs):
                unexplained += len(vs)
    log(f"  [C2] raw coordinate collisions {n_collision} / vertices {n_v}"
        f"  (not explained by component contact points: {unexplained})")

    ok = consistent and disp.max() <= DISP_TOL and unexplained == 0
    stats = dict(disp_median=float(np.median(disp)), disp_p95=float(np.percentile(disp, 95)),
                 disp_max=float(disp.max()), n_collision=n_collision,
                 unexplained_collision=int(unexplained),
                 corner_consistent=bool(consistent))
    return raw_of_vertex, ok, stats


def resolve_nifti(stem, log):
    cands = candidate_files(NIFTI_GLOB, stem, ".nii.gz")
    log(f"  [D] {len(cands)} NIfTI candidates")
    return cands


def to_voxel(raw_xyz, nifti_path, log):
    img = nib.load(nifti_path)
    zooms = np.array(img.header.get_zooms()[:3], dtype=np.float64)
    q = raw_xyz / zooms
    res = np.abs(q - np.round(q))
    on_grid = float((res.max(axis=1) < GRID_TOL).mean())
    vox = np.round(q).astype(np.int32)
    inside = float(np.all((vox >= 0) & (vox <= np.array(img.shape[:3])), axis=1).mean())
    log(f"  [D] {os.path.basename(nifti_path)} zooms {np.round(zooms,6)}"
        f"  on grid {on_grid*100:.2f}%  inside bbox {inside*100:.2f}%")
    stats = dict(zooms=zooms.tolist(), shape=list(img.shape[:3]),
                 grid_residual_max=float(res.max()), on_grid_frac=on_grid,
                 inside_frac=inside)
    return vox, (on_grid == 1.0 and inside == 1.0), stats


def process_case(case, verbose=True):
    lines = []

    def log(msg):
        lines.append(msg)
        if verbose:
            print(msg, flush=True)

    rep = dict(case=case, status="FAIL", reason=None, stages={})
    log(f"=== {case} ===")

    df = load_study_pc(case)
    pc_xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    log(f"  point cloud {len(df)} points (aneurysm {int((df['label']==1).sum())})")

    hits = resolve_source_csv(pc_xyz, case, log)
    if not hits:
        rep["reason"] = "A: no CSV matches every point"
        return rep, lines
    if len(hits) > 1:
        base = hits[0][1]
        for p_other, arr in hits[1:]:
            if arr.shape != base.shape or not np.array_equal(arr, base):
                rep["reason"] = f"A: {len(hits)} fully matching CSVs with different content"
                return rep, lines
        log(f"  [A] {len(hits)} candidates with identical content (copies), accepted")
    csv_path, csv_arr = hits[0]
    stem = Path(csv_path).stem
    rep["stages"]["csv"] = os.path.relpath(csv_path, SMOOTH_ROOT)
    rep["stages"]["csv_duplicates"] = len(hits)
    rep["stages"]["deleted_by_hand"] = int(len(csv_arr) - len(df))

    hits = resolve_smoothed_stl(csv_arr[:, :3], stem, log)
    if not hits:
        rep["reason"] = "B: no smoothed STL with the CSV vertex set"
        return rep, lines
    if len(hits) > 1:
        base = hits[0][1]
        for other in hits[1:]:
            if other[1].shape != base.shape or not np.array_equal(other[1], base):
                rep["reason"] = f"B: {len(hits)} matching smoothed STLs with different content"
                return rep, lines
        log(f"  [B] {len(hits)} candidates with identical content (copies), accepted")
    sm_path, sm_corners, verts, first, inv = hits[0]
    rep["stages"]["smoothed_stl"] = os.path.relpath(sm_path, SMOOTH_ROOT)
    rep["stages"]["stl_duplicates"] = len(hits)

    hits = resolve_raw_and_reproduce(sm_corners, stem, log)
    if len(hits) != 1:
        rep["reason"] = f"C1: {len(hits)} raw meshes reproduce the stored smoothed mesh"
        return rep, lines
    raw_path, pre_corners, corner_comp = hits[0]
    rep["stages"]["raw_stl"] = os.path.relpath(raw_path, CA)

    raw_of_vertex, ok, stats = build_map(
        sm_corners, pre_corners, corner_comp, verts, first, inv, log)
    rep["stages"]["geometry"] = stats
    if not ok:
        rep["reason"] = "C2: geometric cross-check failed"
        return rep, lines

    d, idx = cKDTree(verts.astype(np.float64)).query(pc_xyz, k=1)
    if d.max() >= MATCH_TOL:
        rep["reason"] = f"points do not match smoothed vertices exactly (max {d.max():.2e} mm)"
        return rep, lines
    pt_raw = raw_of_vertex[idx]

    nifti_cands = resolve_nifti(stem, log)
    if not nifti_cands:
        rep["reason"] = "D: no NIfTI candidate"
        return rep, lines
    if len(nifti_cands) > 1:
        ref = nib.load(nifti_cands[0])
        for q in nifti_cands[1:]:
            img2 = nib.load(q)
            if (img2.shape[:3] != ref.shape[:3]
                    or not np.allclose(img2.header.get_zooms()[:3], ref.header.get_zooms()[:3])
                    or not np.allclose(img2.affine, ref.affine)):
                rep["reason"] = f"D: {len(nifti_cands)} NIfTI candidates with different geometry"
                return rep, lines
        log(f"  [D] {len(nifti_cands)} candidates with identical geometry (copies), accepted")
    vox, ok, vstats = to_voxel(pt_raw, nifti_cands[0], log)
    rep["stages"]["voxel"] = vstats
    rep["stages"]["nifti"] = os.path.relpath(nifti_cands[0], CA)
    rep["stages"]["nifti_duplicates"] = len(nifti_cands)
    if not ok:
        rep["reason"] = "D: voxel grid check failed"
        return rep, lines

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        MAP_DIR / f"{case}.npz",
        global_id=df["Global_ID"].to_numpy(),
        point_xyz=pc_xyz,
        label=df["label"].to_numpy().astype(np.int8),
        raw_xyz=pt_raw,
        voxel_ijk=vox,
    )
    rep["status"] = "PASS"
    rep["n_points"] = int(len(df))
    log(f"  => PASS  {MAP_DIR / (case + '.npz')}")
    return rep, lines


def list_cases():
    return sorted(p.stem for p in PC_ROOT.glob("*.txt"))


def main():
    ap = argparse.ArgumentParser(description="point cloud -> raw voxel grid mapping")
    ap.add_argument("--case", help="one case only")
    ap.add_argument("--array-index", type=int, help="case index (array jobs)")
    ap.add_argument("--list-cases", action="store_true")
    ap.add_argument("--raw_root", required=True)
    ap.add_argument("--smooth_root", required=True)
    ap.add_argument("--pc_root", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    configure(args.raw_root, args.smooth_root, args.pc_root, args.out_dir)

    cases = list_cases()
    if args.list_cases:
        print(f"{len(cases)} cases")
        for c in cases:
            print(c)
        return

    if args.case:
        targets = [args.case]
    elif args.array_index is not None:
        if args.array_index >= len(cases):
            sys.exit(f"[ERROR] array-index {args.array_index} >= number of cases {len(cases)}")
        targets = [cases[args.array_index]]
    else:
        targets = cases

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    n_fail = 0
    for case in targets:
        try:
            rep, lines = process_case(case)
        except Exception as e:
            rep = dict(case=case, status="FAIL", reason=f"exception: {type(e).__name__}: {e}")
            lines = [str(e)]
            print(f"[ERROR] {case}: {e}", flush=True)
        (REPORT_DIR / f"{case}.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        if rep["status"] != "PASS":
            n_fail += 1
            print(f"[FAIL] {case}: {rep['reason']}", flush=True)

    print(f"\n=== {len(targets)-n_fail}/{len(targets)} PASS ===")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
