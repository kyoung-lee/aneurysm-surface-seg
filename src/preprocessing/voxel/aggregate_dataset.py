import argparse
import json
import os

import pandas as pd


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def n(d, k):
    return (d or {}).get(k, {}).get("n", 0) if isinstance((d or {}).get(k), dict) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-run", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out_root", required=True)
    args = ap.parse_args()
    OUT_ROOT = args.out_root
    idx = pd.read_csv(os.path.join(OUT_ROOT, args.diag_run, "fragment_index.csv"), dtype={"case": str, "session": str})
    run = os.path.join(OUT_ROOT, args.run_id)
    rows = []
    for _, r in idx.iterrows():
        d = os.path.join(run, "frags", r.frag_dir)
        stt, chk, sts, man = (load(os.path.join(d, f)) for f in ("status.json", "checks.json", "stats.json", "manifest.json"))
        row = dict(split=r.split, fragment=r.fragment, frag_dir=r.frag_dir, case=r.case, session=r.session,
                   patient_id=str(r.case)[:9],
                   data_dir=os.path.relpath(d, run), status=(stt or {}).get("status", "MISSING"))
        if stt and stt.get("status") != "OK":
            row["error"] = (stt.get("tail") or stt.get("error") or "")[-300:]
        if chk:
            row.update(
                c1_on_raw_mesh=chk["1_coords_raw_grid"]["points_on_raw_mesh_vertices"]["pct"] == 100,
                c2_points_on_faces=chk["2_every_point_on_selected_exposed_face"]["pct"] == 100,
                c3_face_corners=chk["3_every_selected_face_corner_present"]["pct"] == 100,
                c3b_faces_in_mesh=chk["3b_faces_exist_in_raw_mesh_no_crop_faces"]["pct"] == 100,
                c4_no_dup=chk["4_no_duplicate_corner"],
                c1b_npz_raw_equals_grid=chk["1_coords_raw_grid"]["raw_xyz_npz_equals_grid"]["pct"] == 100,
                c5_orig_labels=chk["5_original_fragment_labels_reproduced"]["pct"] == 100,
                c5b_orig_points_in_final=chk["5b_original_fragment_points_all_in_final"]["pct"] == 100,
                c6b_no_collision=chk["6b_collisions_all_points"] == 0,
                c7_not_expanded=chk["7_voxel_set_not_expanded"]["equals_diag_any_fragment_corner"],
                c7b_ids_unchanged=chk["7_voxel_set_not_expanded"]["voxel_ids_unchanged_after_point_build"],
                c8_input_binary=set(chk["8_no_label_in_input"]["voxel_input_values"]) <= {0, 1},
                c8b_input_equals_fixed=chk["8_no_label_in_input"]["voxel_input_equals_fixed_set"],
                c9_gt_reproduced=chk["9_gt_as_prediction_reproduces_voxel_truth"]["all_voxels"]["pct"] == 100,
                c9b_gt_reproduced_eval=chk["9_gt_as_prediction_reproduces_voxel_truth"]["eval_voxels"]["pct"] == 100,
                cov_full=chk["9_gt_as_prediction_reproduces_voxel_truth"]["coverage_check"] == "pass",
                collisions=chk["6b_collisions_all_points"])
        if sts:
            p, vl = sts["points"], sts["voxel_labels"]
            row.update(
                voxels=sts["voxel_input"]["n"], points_original=p["original_fragment"], points_final=p["final"],
                points_added=p["added"], points_label_invalid=p["label_invalid"],
                points_aneurysm=p["semantic_label"].get("1", 0), points_vessel=p["semantic_label"].get("0", 0),
                vox_vessel=n(vl, "1"), vox_aneurysm=n(vl, "2"), vox_ignore=n(vl, "-1"),
                vox_eval=sts["eval_voxels"]["n"], vox_mixed_to_aneurysm=sts["diag_mixed"]["now"].get("2", 0),
                vox_diag_partial=sts["diag_partial_missing"]["n"],
                vox_diag_partial_resolved=sts["diag_partial_missing"]["resolved_now_complete"],
                vox_still_missing=sts["voxels_still_missing"]["n"],
                vox_still_missing_from_diag_partial=sts["diag_partial_missing"]["still_missing"],
                vox_aneurysm_with_missing=sts["aneurysm_voxels_with_missing_points"]["n"],
                vessel_points_on_aneurysm_voxels=sts["vessel_points_on_aneurysm_voxels"],
                special_faces=sum(v for k, v in sts["special_faces"].items() if k != "exterior"),
                missing_causes=";".join(sorted(sts["voxels_still_missing"]["causes"].keys())),
                point_mapping_status=json.dumps(p["mapping_status"]))
        if man:
            row.update(scan=man["ids"]["scan"], nifti=man["inputs"]["nifti"], raw_stl=man["inputs"]["raw_stl"])
        rows.append(row)
    df = pd.DataFrame(rows)
    sd = os.path.join(run, "summary")
    os.makedirs(sd, exist_ok=True)
    df.to_csv(os.path.join(sd, "dataset_index.csv"), index=False)
    df[df.status != "OK"].to_csv(os.path.join(sd, "failures.csv"), index=False)
    ok = df[df.status == "OK"]
    checks = [c for c in df.columns if c.startswith("c") and c[1].isdigit()]
    num = ["voxels", "points_original", "points_final", "points_added", "points_label_invalid", "points_aneurysm",
           "points_vessel", "vox_vessel", "vox_aneurysm", "vox_ignore", "vox_eval", "vox_mixed_to_aneurysm",
           "vox_diag_partial", "vox_diag_partial_resolved", "vox_still_missing", "vox_still_missing_from_diag_partial",
           "vox_aneurysm_with_missing",
           "vessel_points_on_aneurysm_voxels", "special_faces", "collisions"]
    summ = dict(
        fragments=int(len(df)), status=df.status.value_counts().to_dict(),
        checks_passed={c: f"{int(ok[c].fillna(False).astype(bool).sum())}/{len(ok)}" for c in checks} if len(ok) else {},
        record_only=dict(coverage_full=f"{int(ok.cov_full.sum())}/{len(ok)}" if len(ok) else "",
                         note="coverage_check warns by design when a fragment has points without a valid label"),
        still_missing_note="vox_still_missing counts every final voxel with a missing point label; "
                           "vox_still_missing_from_diag_partial only those that were diag 4_partial_missing. The rest were "
                           "diag 3_mixed (state5 ranks mixed before partial).",
        by_split={s: int(v) for s, v in ok.split.value_counts().items()} if len(ok) else {},
        pooled_ok={c: int(ok[c].sum()) for c in num if c in ok} if len(ok) else {},
        fragments_with_ignore=int((ok.get("vox_ignore", pd.Series(dtype=int)) > 0).sum()),
        fragments_with_unlabeled_points=int((ok.get("points_label_invalid", pd.Series(dtype=int)) > 0).sum()),
        fragments_with_special_faces=int((ok.get("special_faces", pd.Series(dtype=int)) > 0).sum()),
        note="pooled counts describe these fragments only; not an error rate for other data")
    json.dump(summ, open(os.path.join(sd, "summary.json"), "w"), indent=2, ensure_ascii=False, default=str)
    print(json.dumps(summ, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
