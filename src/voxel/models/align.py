import numpy as np
import torch


class AlignmentError(RuntimeError):
    pass


def dense_gather(logits_grid, frag):
    c = torch.as_tensor(frag.coords, device=logits_grid.device)
    D, H, W = logits_grid.shape[1:]
    if (c[:, 0] >= D).any() or (c[:, 1] >= H).any() or (c[:, 2] >= W).any():
        raise AlignmentError(f"{frag.frag_dir}: coords outside dense output grid")
    return logits_grid[:, c[:, 0], c[:, 1], c[:, 2]].transpose(0, 1)


def batch_coords(frags):
    parts, slices, s = [], [], 0
    for b, f in enumerate(frags):
        cb = np.empty((f.n, 4), dtype=np.int32)
        cb[:, 0] = b
        cb[:, 1:] = f.coords
        parts.append(cb)
        slices.append(slice(s, s + f.n))
        s += f.n
    return np.concatenate(parts, 0), slices


def _keys(coords, shape):
    c = coords.long()
    B, X, Y, Z = shape
    if (c < 0).any() or (c[:, 0] >= B).any() or (c[:, 1] >= X).any() or (c[:, 2] >= Y).any() \
            or (c[:, 3] >= Z).any():
        raise AlignmentError("output coordinate outside the input batch bounds")
    return ((c[:, 0] * X + c[:, 1]) * Y + c[:, 2]) * Z + c[:, 3]


def sparse_align(out_coords, out_feats, in_coords):
    in_c = torch.as_tensor(in_coords, device=out_feats.device).long()
    out_c = out_coords.to(out_feats.device).long()
    shape = (int(in_c[:, 0].max()) + 1, int(in_c[:, 1].max()) + 1, int(in_c[:, 2].max()) + 1,
             int(in_c[:, 3].max()) + 1)
    k_in = _keys(in_c, shape)
    if torch.unique(k_in).numel() != k_in.numel():
        raise AlignmentError("duplicate input coordinates")
    try:
        k_out = _keys(out_c, shape)
    except AlignmentError:
        raise AlignmentError("output has coordinates outside every input fragment "
                             "(extra/foreign rows)") from None
    if torch.unique(k_out).numel() != k_out.numel():
        raise AlignmentError("duplicate output coordinates")
    if k_out.numel() != k_in.numel():
        raise AlignmentError(f"output rows {k_out.numel()} != input rows {k_in.numel()}")
    order = torch.argsort(k_out)
    ks = k_out[order]
    pos = torch.searchsorted(ks, k_in).clamp(max=ks.numel() - 1)
    hit = ks[pos] == k_in
    if not bool(hit.all()):
        miss = int((~hit).sum())
        raise AlignmentError(f"{miss} input voxels have no output row")
    rows = order[pos]
    aligned = out_feats[rows]
    if not torch.equal(out_c[rows, 0], in_c[:, 0]):
        raise AlignmentError("batch index mixed between fragments")
    return aligned


def split_rows(aligned, slices):
    return [aligned[s] for s in slices]
