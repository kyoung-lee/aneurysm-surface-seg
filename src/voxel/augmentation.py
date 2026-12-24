import hashlib

import numpy as np

CONFIG_NAME = "flip_transpose"
# Do not change RNG key
_KEY = "lattice16"


def draw(seed, frag_dir, epoch):
    key = f"{seed}|{frag_dir}|{epoch}|{_KEY}".encode()
    rng = np.random.default_rng(int(hashlib.sha256(key).hexdigest()[:16], 16))
    b = rng.random(4) < 0.5
    return tuple(bool(x) for x in b)


def transform_coords(coords, shape, t):
    c = np.array(coords, dtype=np.int64, copy=True)
    shape = tuple(int(s) for s in shape)
    for ax in range(3):
        if t[ax]:
            c[:, ax] = shape[ax] - 1 - c[:, ax]
    if t[3]:
        c = c[:, [1, 0, 2]]
        shape = (shape[1], shape[0], shape[2])
    return c, shape


def transform_grid(grid, t):
    g = grid
    for ax in range(3):
        if t[ax]:
            g = np.flip(g, axis=ax)
    if t[3]:
        g = np.transpose(g, (1, 0, 2))
    return np.ascontiguousarray(g)


class AugmentedFragment:
    def __init__(self, frag, t):
        self.base, self.t = frag, t
        self.frag_dir = frag.frag_dir
        self.target = frag.target
        self.coords, self.roi_shape = transform_coords(frag.coords, frag.roi_shape, t)
        self.occupancy = transform_grid(frag.occupancy, t)

    @property
    def n(self):
        return self.base.n


def augment_voxel_batch(frags, cfg, epoch):
    if cfg["data"].get("augmentation", "none") != CONFIG_NAME:
        return frags
    return [AugmentedFragment(f, draw(cfg["train"]["seed"], f.frag_dir, epoch)) for f in frags]
