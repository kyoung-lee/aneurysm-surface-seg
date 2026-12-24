import argparse
import csv
import os

import numpy as np
import torch
import yaml

from voxel import engine
from voxel.common import write_json
from voxel.data_utils import folds as splits
from voxel.data_utils.dataset import load_fragments
from voxel.models.factory import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--checkpoint", choices=["best", "last"], default="best")
    a = p.parse_args()

    with open(os.path.join(a.run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    thr = cfg["eval"]["threshold"]
    out_dir = os.path.join(a.run_dir, "eval", f"{a.split}_{a.checkpoint}")
    os.makedirs(os.path.join(out_dir, "predictions"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = cfg["data"]
    split = splits.load(ds["split"], ds["dataset_run"])
    frags = load_fragments(ds["dataset_run"], splits.parts(split, ds["fold"])[a.split], ds["schema"], ds["policy"])

    model = build_model(cfg["model"]).to(device)
    ck = torch.load(os.path.join(a.run_dir, "checkpoints", f"{a.checkpoint}.pt"), map_location=device,
                    weights_only=False)
    model.load_state_dict(ck["model"])

    preds = engine.predict(model, frags, cfg["train"]["eval_batch_size"], device)
    rows = engine.evaluate_rows(preds, frags, thr)
    for f in frags:
        pr = preds[f.frag_dir]
        prob = np.empty(f.n, dtype=np.float32)
        prob[pr["voxel_id"]] = pr["prob"]
        np.savez_compressed(os.path.join(out_dir, "predictions", f"{f.frag_dir}.npz"),
                            voxel_id=np.arange(f.n, dtype=np.int64), prob_aneurysm=prob,
                            pred=(prob >= thr).astype(np.int8), eval_mask=f.eval_mask, stored_label=f.stored_label)
    with open(os.path.join(out_dir, "fragment_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = {"split": a.split, "fold": ds["fold"], "checkpoint": a.checkpoint, "checkpoint_epoch": ck["epoch"],
               "threshold": thr, "metrics": engine.summarize(rows)}
    write_json(os.path.join(out_dir, "summary.json"), summary)
    s = summary["metrics"]
    print(f"{a.split} n={s['n_fragments']} macro_dice={s['macro_dice']:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
