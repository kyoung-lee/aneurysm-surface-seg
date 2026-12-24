import torch
import torch.nn.functional as F

from voxel.data_utils.dataset import IGNORE_INDEX


def fragment_loss(logits, target, ce_weight=1.0, dice_weight=1.0, dice_smooth=1.0, class_weight=None):
    valid = target != IGNORE_INDEX
    if not bool(valid.any()):
        return None
    lg, tg = logits[valid], target[valid]
    # CE + DICE
    ce = F.cross_entropy(lg, tg, weight=class_weight)
    p = torch.softmax(lg, 1)[:, 1]
    g = (tg == 1).float()
    dice = 1.0 - (2.0 * (p * g).sum() + dice_smooth) / (p.sum() + g.sum() + dice_smooth)
    return {"loss": ce_weight * ce + dice_weight * dice, "ce": ce, "dice": dice}


def batch_loss(per_frag_logits, frags, cfg_loss, device):
    terms = []
    for lg, f in zip(per_frag_logits, frags):
        t = torch.as_tensor(f.target, device=device)
        r = fragment_loss(lg, t, cfg_loss.get("ce_weight", 1.0), cfg_loss.get("dice_weight", 1.0),
                          cfg_loss.get("dice_smooth", 1.0))
        if r is not None:
            terms.append(r)
    if not terms:
        return None
    out = {k: torch.stack([t[k] for t in terms]).mean() for k in ("loss", "ce", "dice")}
    out["n_fragments"] = len(terms)
    out["n_skipped"] = len(frags) - len(terms)
    return out
