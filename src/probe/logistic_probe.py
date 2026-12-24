import argparse
import glob
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
SPLIT_SEED = 42


def make_split(y, groups, seed=SPLIT_SEED):
    fold = np.full(len(y), -1, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for p, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[te] = p
    return fold


def run_probe(X, y, fold):
    prob = np.full(len(y), np.nan)
    aucs = []
    for p in range(N_SPLITS):
        te = fold == p
        tr = (fold >= 0) & ~te
        sc = StandardScaler().fit(X[tr])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            lp = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=2000,
                                    class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        pr = lp.predict_proba(sc.transform(X[te]))[:, 1]
        prob[te] = pr
        aucs.append(roc_auc_score(y[te], pr))
    return prob, aucs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="append", required=True, metavar="NAME=GLOB",
                    help="one entry per model; the glob matches its per-checkpoint feature files")
    ap.add_argument("--groups", required=True, help="feature npz with `cases` (patient groups)")
    ap.add_argument("--out", required=True, help="output CSV")
    a = ap.parse_args()

    g = np.load(a.groups, allow_pickle=True)
    file_ids, y = [str(x) for x in g["file_ids"]], g["labels"].astype(int)
    fold = make_split(y, np.array([str(x) for x in g["cases"]]))

    rows, oof = [], {}
    for entry in a.features:
        name, pattern = entry.split("=", 1)
        files = sorted(glob.glob(pattern))
        if not files:
            raise SystemExit(f"no files for {name}: {pattern}")
        ckpt_auc = []
        for c, f in enumerate(files):
            d = np.load(f, allow_pickle=True)
            if [str(x) for x in d["file_ids"]] != file_ids or not (d["labels"].astype(int) == y).all():
                raise SystemExit(f"fragment order or labels differ: {f}")
            prob, aucs = run_probe(d["features_max"].astype(np.float64), y, fold)
            oof[f"{name}|{c}"] = prob
            ckpt_auc.append(np.mean(aucs))
        rows.append(dict(model=name, n_checkpoints=len(files), auroc=np.mean(ckpt_auc),
                         auroc_sd_checkpoints=np.std(ckpt_auc, ddof=1) if len(files) > 1 else np.nan))
        print(f"{name}: AUROC {rows[-1]['auroc']:.3f} ({len(files)} checkpoints)")
    pd.DataFrame(rows).to_csv(a.out, index=False)
    np.savez(a.out.rsplit(".", 1)[0] + "_oof.npz", probe_fold=fold, labels=y, file_ids=np.array(file_ids),
             **{k.replace("|", "_ckpt"): v for k, v in oof.items()})
    print("saved", a.out)


if __name__ == "__main__":
    main()
