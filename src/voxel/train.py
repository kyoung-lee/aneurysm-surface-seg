import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import yaml

from voxel import engine
from voxel.common import load_config, set_by_dotted, write_json
from voxel.data_utils import folds as splits
from voxel.data_utils.dataset import load_fragments
from voxel.models.factory import build_model, count_parameters

LOG_FIELDS = ["epoch", "lr", "train_loss", "train_ce", "train_dice_loss", "steps",
              "val_norm_dice", "val_macro_dice", "best_val_norm_dice", "best_epoch", "epoch_sec"]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="YAML in configs/voxel/ or a path")
    p.add_argument("--dataset", required=True, help="voxel dataset directory (preprocessing/voxel)")
    p.add_argument("--split", required=True, help="split json (voxel.data_utils.folds)")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output_dir", default="outputs/voxel")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_optim(model, cfg):
    t = cfg["train"]
    s = t["scheduler"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s.get("t_max", t["max_epochs"]),
                                                     eta_min=s["eta_min"])
    return opt, sch


def save_ckpt(path, model, opt, sch, epoch, state):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sch.state_dict(), "epoch": epoch, "state": state}, tmp)
    os.replace(tmp, path)


def main():
    a = get_args()
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_by_dotted(cfg, k, v)
    if a.seed is not None:
        cfg["train"]["seed"] = a.seed
    cfg["data"].update(dataset_run=a.dataset, split=a.split, fold=a.fold)
    seed = cfg["train"]["seed"]

    run_dir = os.path.join(a.output_dir, cfg["model"]["name"], f"fold{a.fold}_seed{seed}")
    ck_dir = os.path.join(run_dir, "checkpoints")
    if os.path.exists(run_dir):
        raise SystemExit(f"{run_dir} exists")
    os.makedirs(ck_dir)

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = cfg["data"]
    split = splits.load(ds["split"], ds["dataset_run"])
    fold_parts = splits.parts(split, ds["fold"])
    train = load_fragments(ds["dataset_run"], fold_parts["train"], ds["schema"], ds["policy"])
    val = load_fragments(ds["dataset_run"], fold_parts["val"], ds["schema"], ds["policy"])

    model = build_model(cfg["model"]).to(device)
    opt, sch = build_optim(model, cfg)
    rng = np.random.default_rng(seed)
    n_params, _ = count_parameters(model)

    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    write_json(os.path.join(run_dir, "run_info.json"),
               {"n_train": len(train), "n_val": len(val), "n_params": n_params,
                "split_sha256": split["content_sha256"], "started": time.strftime("%Y-%m-%d %H:%M:%S")})

    logf = open(os.path.join(run_dir, "train_log.csv"), "w", newline="")
    w = csv.DictWriter(logf, fieldnames=LOG_FIELDS)
    w.writeheader()

    t = cfg["train"]
    patience = t.get("early_stopping_patience")
    state = {"best_val_norm_dice": -1.0, "best_epoch": -1, "bad_epochs": 0, "stopped": "max_epochs"}
    for epoch in range(t["max_epochs"]):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        tr = engine.train_epoch(model, train, opt, cfg, rng, device, epoch=epoch)
        sch.step()
        preds = engine.predict(model, val, t["eval_batch_size"], device)
        summ = engine.summarize(engine.evaluate_rows(preds, val, cfg["eval"]["threshold"]))
        vs = summ["norm_dice"]
        # Save best val Dice
        if vs > state["best_val_norm_dice"]:
            state.update(best_val_norm_dice=vs, best_epoch=epoch, bad_epochs=0)
            save_ckpt(os.path.join(ck_dir, "best.pt"), model, opt, sch, epoch, state)
        else:
            state["bad_epochs"] += 1
        row = {"epoch": epoch, "lr": lr, "train_loss": tr["loss"], "train_ce": tr["ce"],
               "train_dice_loss": tr["dice"], "steps": tr["steps"], "val_norm_dice": vs,
               "val_macro_dice": summ["macro_dice"], "best_val_norm_dice": state["best_val_norm_dice"],
               "best_epoch": state["best_epoch"], "epoch_sec": round(time.time() - t0, 2)}
        w.writerow(row)
        logf.flush()
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        stop = patience is not None and state["bad_epochs"] >= patience
        if stop:
            state["stopped"] = f"early stopping at epoch {epoch}"
        save_ckpt(os.path.join(ck_dir, "last.pt"), model, opt, sch, epoch, state)
        if stop:
            break
    logf.close()
    write_json(os.path.join(run_dir, "final.json"), {**state, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    print("done", run_dir, state, flush=True)


if __name__ == "__main__":
    main()
