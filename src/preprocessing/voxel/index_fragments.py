import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(name)[0]).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--internal_root", required=True, help="fragment root (train/, test/)")
    ap.add_argument("--map_dir", required=True, help="point_to_voxel_map.py output")
    ap.add_argument("--out_root", required=True)
    args = ap.parse_args()
    INTERNAL_ROOT, MAP_DIR, OUT_ROOT = args.internal_root, args.map_dir, args.out_root
    out = os.path.join(OUT_ROOT, args.run_id)
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "fragment_index.csv")
    if os.path.exists(dst):
        raise SystemExit(f"exists, refusing to overwrite: {dst}")

    gid_parts, case_parts = [], []
    cases = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(MAP_DIR, "maps", "*.npz")))
    for i, c in enumerate(cases):
        g = np.load(os.path.join(MAP_DIR, "maps", f"{c}.npz"))["global_id"]
        gid_parts.append(g)
        case_parts.append(np.full(len(g), i, np.int32))
    gid = np.concatenate(gid_parts)
    cid = np.concatenate(case_parts)
    order = np.argsort(gid, kind="stable")
    gid, cid = gid[order], cid[order]
    dup = int((np.diff(gid) == 0).sum())
    print(f"map cases {len(cases)} | Global_IDs {len(gid)} | duplicated across/within cases {dup}")

    reports = {c: json.load(open(os.path.join(MAP_DIR, "reports", f"{c}.json"))) for c in cases}

    rows = []
    for split in ("train", "test"):
        for f in sorted(glob.glob(os.path.join(INTERNAL_ROOT, split, "*.txt"))):
            d = np.loadtxt(f)
            g = d[:, 0].astype(np.int64)
            pos = np.searchsorted(gid, g)
            pos = np.clip(pos, 0, len(gid) - 1)
            found = gid[pos] == g
            name = os.path.basename(f)
            r = dict(split=split, fragment=f"{split}/{name}", frag_dir=f"{split}__{sanitize(name)}",
                     n_points=len(d), n_aneurysm=int((d[:, 7] > 0).sum()))
            owners = np.unique(cid[pos[found]])
            if not found.all():
                r.update(status="FAIL", reason=f"{int((~found).sum())}/{len(g)} Global_IDs not in any map npz")
            elif len(owners) != 1:
                r.update(status="FAIL", reason=f"Global_IDs spread over {len(owners)} cases")
            else:
                c = cases[owners[0]]
                rep = reports[c]
                r.update(status="OK", reason="", case=c, session=rep["stages"]["raw_stl"][:4],
                         raw_stl=rep["stages"]["raw_stl"],
                         name_matches_case=name.startswith(c))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(dst, index=False)
    print(df.status.value_counts().to_string())
    print("name does not start with case:", int((df.status.eq("OK") & ~df.name_matches_case.fillna(True).astype(bool)).sum()))
    print(df[df.status == "FAIL"][["fragment", "reason"]].assign(
        fragment=lambda x: x.fragment.str.replace(r"\d{6}", "******", regex=True)).to_string(index=False))
    print("saved:", dst)


if __name__ == "__main__":
    main()
