import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from voxel.models.align import dense_gather


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout, groups):
        super().__init__(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout),
            nn.ReLU(inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout),
            nn.ReLU(inplace=True))


class DenseUNet3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, channels=(16, 32, 64, 128), gn_groups=8):
        super().__init__()
        self.channels = tuple(channels)
        self.n_down = len(channels) - 1
        self.enc = nn.ModuleList()
        cin = in_channels
        for c in channels:
            self.enc.append(ConvBlock(cin, c, min(gn_groups, c)))
            cin = c
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for hi, lo in zip(channels[::-1][:-1], channels[::-1][1:]):
            self.up.append(nn.ConvTranspose3d(hi, lo, 2, stride=2))
            self.dec.append(ConvBlock(2 * lo, lo, min(gn_groups, lo)))
        self.head = nn.Conv3d(channels[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if i < self.n_down:
                skips.append(x)
                x = F.max_pool3d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


def pad_to_multiple(occ, m):
    shape = np.array(occ.shape)
    target = ((shape + m - 1) // m) * m
    pads = target - shape
    out = np.zeros(tuple(target), dtype=np.float32)
    out[:shape[0], :shape[1], :shape[2]] = occ
    return out, pads


class DenseAdapter(nn.Module):
    kind = "dense"

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, frags):
        par = next(self.net.parameters())
        out = []
        for f in frags:
            vol, _ = pad_to_multiple(f.occupancy, 2 ** self.net.n_down)
            x = torch.from_numpy(vol)[None, None].to(par.device, par.dtype)
            logits = self.net(x)[0]
            out.append(dense_gather(logits, f))
        return out
