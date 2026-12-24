import math

import numpy as np

STORED_VESSEL, STORED_ANEURYSM = 1, 2


def confusion(prob_aneurysm, stored_label, eval_mask, threshold=0.5):
    m = np.asarray(eval_mask, bool)
    pred = np.asarray(prob_aneurysm)[m] >= threshold
    gt = np.asarray(stored_label)[m] == STORED_ANEURYSM
    if not set(np.unique(np.asarray(stored_label)[m]).tolist()) <= {1, 2}:
        raise ValueError("eval voxel with stored label outside {1,2}")
    return {"tp": int((pred & gt).sum()), "fp": int((pred & ~gt).sum()),
            "fn": int((~pred & gt).sum()), "tn": int((~pred & ~gt).sum())}


def from_counts(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    empty_both = (tp + fp + fn) == 0
    out = {
        "dice": 1.0 if empty_both else 2 * tp / (2 * tp + fp + fn),
        "iou": 1.0 if empty_both else tp / (tp + fp + fn),
        "precision": (tp / (tp + fp)) if (tp + fp) else (math.nan if (tp + fn) == 0 else 0.0),
        "recall": (tp / (tp + fn)) if (tp + fn) else math.nan,
        "accuracy": (tp + tn) / n if n else math.nan,
        "vessel_dice": (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) else 1.0,
        "n_eval": n, "empty_both": empty_both,
    }
    out.update(c)
    return out


def fragment_metrics(prob_aneurysm, stored_label, eval_mask, threshold=0.5):
    return from_counts(confusion(prob_aneurysm, stored_label, eval_mask, threshold))


KEYS = ("dice", "iou", "precision", "recall", "accuracy", "vessel_dice")


def aggregate(rows):
    out = {"n_fragments": len(rows)}
    if not rows:
        return out
    for k in KEYS:
        v = np.array([r[k] for r in rows], float)
        out[f"macro_{k}"] = float(np.nanmean(v)) if np.isfinite(v).any() else math.nan
        out[f"macro_{k}_n"] = int(np.isfinite(v).sum())
        out[f"macro_{k}_sd"] = float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else math.nan
    tot = {k: int(sum(r[k] for r in rows)) for k in ("tp", "fp", "fn", "tn")}
    for k, v in from_counts(tot).items():
        if k in KEYS or k in ("tp", "fp", "fn", "tn"):
            out[f"micro_{k}"] = v
    nrm = {k: sum(r[k] / r["n_eval"] for r in rows if r["n_eval"]) for k in ("tp", "fp", "fn")}
    den = 2 * nrm["tp"] + nrm["fp"] + nrm["fn"]
    out["norm_dice"] = 2 * nrm["tp"] / den if den else 1.0
    by_p = {}
    for r in rows:
        by_p.setdefault(r["patient_id"], []).append(r)
    out["n_patients"] = len(by_p)
    for k in KEYS:
        pm = [np.nanmean([r[k] for r in rs]) if np.isfinite([r[k] for r in rs]).any() else math.nan
              for rs in by_p.values()]
        pm = np.array(pm, float)
        out[f"patient_{k}"] = float(np.nanmean(pm)) if np.isfinite(pm).any() else math.nan
    out["n_precision_zero_no_pred"] = int(sum(1 for r in rows if (r["tp"] + r["fp"]) == 0))
    return out
