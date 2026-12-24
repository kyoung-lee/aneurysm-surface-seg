import struct

import numpy as np


def voxel_set_faces(mask, offset, zooms):
    mask = np.asarray(mask, bool)
    offset = np.asarray(offset, np.int64)
    zooms = np.asarray(zooms, np.float64)
    tris = []
    for a in range(3):
        u, v = [x for x in range(3) if x != a]
        pad = [(0, 0)] * 3
        pad[a] = (1, 1)
        fp = np.pad(mask, pad)
        lo = np.take(fp, np.arange(0, fp.shape[a] - 1), axis=a)
        hi = np.take(fp, np.arange(1, fp.shape[a]), axis=a)
        for outward_positive, sel in ((True, lo & ~hi), (False, ~lo & hi)):
            idx = np.argwhere(sel)
            if len(idx) == 0:
                continue
            base = idx + offset
            c = np.zeros((len(idx), 4, 3), np.float64)
            for n, (du, dv) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                c[:, n] = base
                c[:, n, u] += du
                c[:, n, v] += dv
            c *= zooms
            right_handed = (u - a) % 3 == 1
            ccw = outward_positive == right_handed
            order = (0, 1, 2, 0, 2, 3) if ccw else (0, 2, 1, 0, 3, 2)
            tris.append(c[:, order].reshape(-1, 3, 3))
    if not tris:
        return np.zeros((0, 3, 3), np.float32)
    return np.concatenate(tris).astype(np.float32)


def write_stl(path, tris, header="surface_voxel"):
    tris = np.asarray(tris, np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0).astype(np.float32)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tris
    with open(path, "wb") as fh:
        fh.write(header.encode()[:80].ljust(80, b" "))
        fh.write(struct.pack("<I", len(tris)))
        fh.write(rec.tobytes())
    return len(tris)


def write_voxels_stl(path, mask, offset, zooms, header="surface_voxel"):
    return write_stl(path, voxel_set_faces(mask, offset, zooms), header)


def write_ply_points(path, xyz):
    xyz = np.asarray(xyz, np.float64)
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(fh, xyz, fmt="%.6f")
    return len(xyz)
