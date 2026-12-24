import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

NPOINTS = 2048
SEED = 42

MODELS = {
    "pointnet2": dict(module="point.models.pointnet2"),
    "pointnext": dict(module="point.models.pointnext", style="pointnext"),
    "point_transformer": dict(module="point.models.point_transformer", cls="SegmentationModel",
                              kwargs=dict(nsample_list=[16, 32])),
}


def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    return pc / m


def load_pointcloud(path, npoints=NPOINTS, seed=SEED):
    rng = np.random.default_rng(seed)
    data = np.loadtxt(path).astype(np.float32)
    if data.ndim == 1:
        data = data[None, :]
    coords = data[:, 1:7] if data.shape[1] == 8 else data[:, 0:6]
    point_set = coords[:, 0:6].copy()
    n_orig = point_set.shape[0]
    if n_orig < 1000:
        add = rng.choice(n_orig, 1000 - n_orig, replace=True)
        point_set = np.vstack([point_set, point_set[add]])
    point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])
    n = point_set.shape[0]
    choice = rng.choice(n, npoints, replace=(n < npoints))
    return point_set[choice, :], n_orig


def load_encoder(cfg, ckpt_path, device):
    mod = importlib.import_module(cfg["module"])
    ctor = getattr(mod, cfg["cls"]) if "cls" in cfg else mod.get_model
    net = ctor(part_num=2, normal_channel=True, **cfg.get("kwargs", {}))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"], strict=True)
    encoder = net.get_encoder()
    encoder.eval().to(device)
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


@torch.no_grad()
def encoder_forward(encoder, x, style):
    if style == "pointnext":
        feat = x[:, 3:6, :]
        pos = x[:, :3, :].permute(0, 2, 1).contiguous()
        return encoder(pos, feat)[-1][1]
    out = encoder(x)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def extract_one(encoder, point_set, device, style):
    x = torch.from_numpy(point_set).float().to(device).transpose(0, 1).unsqueeze(0)
    feats = encoder_forward(encoder, x, style)
    if feats.dim() == 2:
        feats = feats.unsqueeze(-1)
    return (torch.max(feats, dim=2)[0].squeeze(0).cpu().numpy(),
            torch.mean(feats, dim=2).squeeze(0).cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--fragments", required=True, help="fragment list json")
    ap.add_argument("--out", required=True, help="output .npz")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sel = json.loads(Path(args.fragments).read_text())
    samples = [(p, 1) for p in sel["aneurysm_files"]] + [(p, 0) for p in sel["selected_vessel_files"]]
    loaded = [(Path(p).stem, lab, *load_pointcloud(p)) for p, lab in samples]
    cfg = MODELS[args.model]
    encoder = load_encoder(cfg, args.checkpoint, device)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    fmax, favg = [], []
    for _, _, ps, _ in loaded:
        # FPS start point
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        a, b = extract_one(encoder, ps, device, cfg.get("style", "default"))
        fmax.append(a)
        favg.append(b)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, features_max=np.stack(fmax), features_avg=np.stack(favg),
             labels=np.array([l for _, l, _, _ in loaded], dtype=np.int64),
             point_counts=np.array([c for _, _, _, c in loaded], dtype=np.int64),
             file_ids=np.array([f for f, _, _, _ in loaded]))
    print(f"saved {args.out}: {len(loaded)} fragments, feature dim {len(fmax[0])}")


if __name__ == "__main__":
    main()
