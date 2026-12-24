import numpy as np
import torch
import torch.nn as nn

from voxel.models.align import batch_coords, sparse_align, split_rows

try:
    import spconv.pytorch as spconv
    SPCONV_IMPORT_ERROR = None
except Exception as e:
    spconv = None
    SPCONV_IMPORT_ERROR = f"{type(e).__name__}: {e}"


BN_MOMENTUM = 0.01


def _bn(c):
    return nn.BatchNorm1d(c, eps=1e-4, momentum=BN_MOMENTUM)


def _feat(x, fn):
    return x.replace_feature(fn(x.features))


class BNReLUSubM(nn.Module):
    def __init__(self, a, b, key):
        super().__init__()
        self.bn = _bn(a)
        self.conv = spconv.SubMConv3d(a, b, 3, bias=False, indice_key=key)

    def forward(self, x):
        x = _feat(x, lambda f: torch.relu(self.bn(f)))
        return self.conv(x)


class Level(nn.Module):
    def __init__(self, planes, reps, level=0):
        super().__init__()
        p = planes[0]
        self.pre = nn.ModuleList([BNReLUSubM(p, p, f"subm{level}") for _ in range(reps)])
        self.has_child = len(planes) > 1
        if self.has_child:
            q = planes[1]
            self.down_bn = _bn(p)
            self.down = spconv.SparseConv3d(p, q, 2, stride=2, bias=False, indice_key=f"down{level}")
            self.child = Level(planes[1:], reps, level + 1)
            self.up_bn = _bn(q)
            self.up = spconv.SparseInverseConv3d(q, p, 2, indice_key=f"down{level}", bias=False)
            self.post = nn.ModuleList([BNReLUSubM(2 * p if i == 0 else p, p, f"subm{level}")
                                       for i in range(reps)])

    def forward(self, x):
        for m in self.pre:
            x = m(x)
        if not self.has_child:
            return x
        y = _feat(x, lambda f: torch.relu(self.down_bn(f)))
        y = self.down(y)
        y = self.child(y)
        y = _feat(y, lambda f: torch.relu(self.up_bn(f)))
        y = self.up(y)
        if not torch.equal(y.indices, x.indices):
            raise RuntimeError("inverse conv did not restore the skip's active set/order")
        x = x.replace_feature(torch.cat([x.features, y.features], 1))
        for m in self.post:
            x = m(x)
        return x


class SSCNUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, planes=(16, 32, 64, 128), reps=2,
                 bn_momentum=0.01):
        super().__init__()
        if spconv is None:
            raise ImportError(f"spconv not importable ({SPCONV_IMPORT_ERROR})")
        global BN_MOMENTUM
        BN_MOMENTUM = bn_momentum
        self.planes = tuple(planes)
        self.n_down = len(planes) - 1
        self.input_conv = spconv.SubMConv3d(in_channels, planes[0], 3, bias=False, indice_key="subm0")
        self.unet = Level(self.planes, reps)
        self.out_bn = _bn(planes[0])
        self.linear = nn.Linear(planes[0], out_channels)

    def forward(self, x):
        x = self.input_conv(x)
        x = self.unet(x)
        return x.replace_feature(self.linear(torch.relu(self.out_bn(x.features))))


class SSCNAdapter(nn.Module):
    kind = "sparse"

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward_coords(self, in_coords):
        dev = next(self.net.parameters()).device
        m = 2 ** self.net.n_down
        hi = in_coords[:, 1:].max(0) + 1
        shape = (((hi + m - 1) // m) * m).tolist()
        idx = torch.from_numpy(np.ascontiguousarray(in_coords, dtype=np.int32)).to(dev)
        feats = torch.ones((len(idx), 1), dtype=torch.float32, device=dev)
        x = spconv.SparseConvTensor(feats, idx, shape, int(in_coords[:, 0].max()) + 1)
        y = self.net(x)
        return sparse_align(y.indices, y.features, in_coords)

    def forward(self, frags):
        in_coords, slices = batch_coords(frags)
        return split_rows(self.forward_coords(in_coords), slices)
