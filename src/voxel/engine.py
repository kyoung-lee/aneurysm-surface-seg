import numpy as np
import torch

from voxel import metrics
from voxel.augmentation import augment_voxel_batch
from voxel.losses import batch_loss


class CoverageError(RuntimeError):
    pass


def optimizer_groups(n, effective, rng, shuffle=True):
    order = np.arange(n)
    if shuffle:
        rng.shuffle(order)
    return [order[s:s + effective] for s in range(0, n, effective)]


def train_epoch(model, frags, optimizer, cfg, rng, device, epoch=None):
    model.train()
    bs = cfg["train"]["batch_size"]
    accum = cfg["train"].get("grad_accum_steps", 1)
    clip = cfg["train"].get("grad_clip_norm")
    logs = {"loss": 0.0, "ce": 0.0, "dice": 0.0, "n": 0, "steps": 0}
    for group in optimizer_groups(len(frags), bs * accum, rng):
        optimizer.zero_grad(set_to_none=True)
        micro = [group[s:s + bs] for s in range(0, len(group), bs)]
        for mb in micro:
            fb = augment_voxel_batch([frags[i] for i in mb], cfg, epoch)
            out = batch_loss(model(fb), fb, cfg["loss"], device)
            if out is None:
                continue
            w = out["n_fragments"] / len(group)
            loss = out["loss"] * w
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            for k in ("loss", "ce", "dice"):
                logs[k] += float(out[k]) * out["n_fragments"]
            logs["n"] += out["n_fragments"]
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError("non-finite gradient")
        optimizer.step()
        logs["steps"] += 1
    for k in ("loss", "ce", "dice"):
        logs[k] = logs[k] / max(logs["n"], 1)
    return logs


@torch.no_grad()
def predict(model, frags, batch_size, device):
    model.eval()
    preds = {}
    for s in range(0, len(frags), batch_size):
        fb = frags[s:s + batch_size]
        logits = model(fb)
        for lg, f in zip(logits, fb):
            if lg.shape != (f.n, 2):
                raise CoverageError(f"{f.frag_dir}: logits {tuple(lg.shape)} != ({f.n}, 2)")
            if not torch.isfinite(lg).all():
                raise FloatingPointError(f"{f.frag_dir}: non-finite logits")
            prob = torch.softmax(lg.float(), 1)[:, 1].cpu().numpy()
            preds[f.frag_dir] = {"prob": prob, "voxel_id": f.voxel_id.copy()}
    check_coverage(preds, frags)
    return preds


def check_coverage(preds, frags):
    names = [f.frag_dir for f in frags]
    if set(preds) != set(names) or len(names) != len(set(names)):
        raise CoverageError("prediction set != fragment set")
    for f in frags:
        p = preds[f.frag_dir]
        vid = p["voxel_id"]
        if len(vid) != f.n or not np.array_equal(np.sort(vid), np.arange(f.n)) \
                or len(p["prob"]) != f.n:
            raise CoverageError(f"{f.frag_dir}: voxel coverage broken")
        if not np.isfinite(p["prob"]).all():
            raise CoverageError(f"{f.frag_dir}: non-finite probability")
    return True


def evaluate_rows(preds, frags, threshold=0.5):
    rows = []
    for f in frags:
        p = preds[f.frag_dir]
        prob = np.empty(f.n)
        prob[p["voxel_id"]] = p["prob"]
        m = metrics.fragment_metrics(prob, f.stored_label, f.eval_mask, threshold)
        m.update({"frag_dir": f.frag_dir, "patient_id": f.patient_id, "split": f.split})
        rows.append(m)
    return rows


def summarize(rows):
    return metrics.aggregate(rows)
