import torch
import torch.nn as nn
import torch.nn.functional as F

from point.models.pointnet2_utils import (
    index_points,
    farthest_point_sample,
    query_ball_point,
    PointNetFeaturePropagation,
)


def _mlp2d(channels):
    layers = []
    for i in range(len(channels) - 1):
        layers += [
            nn.Conv2d(channels[i], channels[i + 1], kernel_size=1, bias=False),
            nn.BatchNorm2d(channels[i + 1]),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


def _group(xyz, new_xyz, feat, radius, nsample):
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx)
    grouped_xyz = (grouped_xyz - new_xyz.unsqueeze(2)) / radius

    if feat is not None:
        grouped_feat = index_points(feat, idx)
        grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
    else:
        grouped = grouped_xyz

    return grouped.permute(0, 3, 1, 2).contiguous()


class LocalAggregation(nn.Module):
    def __init__(self, in_channel, out_channel, radius, nsample):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        self.mlp = _mlp2d([in_channel + 3, out_channel])

    def forward(self, xyz, feat):
        grouped = _group(xyz, xyz, feat.permute(0, 2, 1), self.radius, self.nsample)
        return self.mlp(grouped).max(dim=-1)[0]


class InvResMLP(nn.Module):
    def __init__(self, channel, radius, nsample, expansion=4):
        super().__init__()
        self.la = LocalAggregation(channel, channel, radius, nsample)
        hidden = channel * expansion
        self.pw = nn.Sequential(
            nn.Conv1d(channel, hidden, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channel, kernel_size=1, bias=False),
            nn.BatchNorm1d(channel),
        )

    def forward(self, xyz, feat):
        identity = feat
        out = self.la(xyz, feat)
        out = self.pw(out)
        return F.relu(out + identity, inplace=True)


class SetAbstraction(nn.Module):
    def __init__(self, npoint, in_channel, out_channel, radius, nsample):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp = _mlp2d([in_channel + 3, out_channel, out_channel])

    def forward(self, xyz, feat):
        idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, idx)
        grouped = _group(xyz, new_xyz, feat.permute(0, 2, 1),
                         self.radius, self.nsample)
        new_feat = self.mlp(grouped).max(dim=-1)[0]
        return new_xyz, new_feat


class PointNeXtEncoder(nn.Module):
    def __init__(self, in_channel=3, width=32, radius=0.1, nsample=32,
                 blocks=(1, 1, 1, 1), radius_scaling=2.0, npoint=2048):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channel, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )

        self.stages = nn.ModuleList()
        self.stage_channels = []
        c_in = width
        r = radius
        n = npoint
        for i, n_blocks in enumerate(blocks):
            c_out = width * (2 ** (i + 1))
            n = max(n // 4, 1)
            r = r if i == 0 else r * radius_scaling

            sa = SetAbstraction(npoint=n, in_channel=c_in, out_channel=c_out,
                                radius=r, nsample=nsample)
            res = nn.ModuleList([
                InvResMLP(c_out, radius=r, nsample=nsample)
                for _ in range(n_blocks - 1)
            ])
            self.stages.append(nn.ModuleList([sa, res]))
            self.stage_channels.append(c_out)
            c_in = c_out

        self.width = width
        self.out_channel = c_in

    def forward(self, xyz, feat):
        f = self.stem(feat)
        skips = [(xyz, f)]

        for sa, res in self.stages:
            xyz, f = sa(xyz, f)
            for block in res:
                f = block(xyz, f)
            skips.append((xyz, f))

        return skips


class SegmentationModel(nn.Module):
    def __init__(self, part_num=2, normal_channel=True,
                 width=32, blocks=(1, 1, 1, 1), radius=0.1, nsample=32,
                 dropout=0.5, npoint=2048):
        super().__init__()
        self.part_num = part_num
        self.normal_channel = normal_channel

        in_channel = 3

        self.encoder = PointNeXtEncoder(
            in_channel=in_channel, width=width, radius=radius, nsample=nsample,
            blocks=blocks, npoint=npoint,
        )

        cs = self.encoder.stage_channels
        dec = [width] + cs
        self.fps = nn.ModuleList()
        prev = dec[-1]
        for i in range(len(cs) - 1, -1, -1):
            skip_c = dec[i]
            out_c = max(skip_c, width)
            self.fps.append(PointNetFeaturePropagation(prev + skip_c, [out_c, out_c]))
            prev = out_c

        self.head = nn.Sequential(
            nn.Conv1d(prev, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Conv1d(128, part_num, kernel_size=1),
        )

    def forward(self, xyz, label=None):
        if self.normal_channel and xyz.size(1) >= 6:
            feat = xyz[:, 3:6, :]
            pos = xyz[:, :3, :]
        else:
            pos = xyz[:, :3, :]
            feat = pos

        pos = pos.permute(0, 2, 1).contiguous()
        skips = self.encoder(pos, feat)

        xyz_up, f_up = skips[-1]
        for i, fp in enumerate(self.fps):
            xyz_skip, f_skip = skips[-2 - i]
            f_up = fp(xyz_skip.permute(0, 2, 1), xyz_up.permute(0, 2, 1),
                      f_skip, f_up)
            xyz_up = xyz_skip

        out = self.head(f_up)
        out = F.log_softmax(out, dim=1)
        out = out.permute(0, 2, 1).contiguous()
        return out, None

    def get_encoder(self):
        return self.encoder


def get_model(part_num=2, normal_channel=True):
    return SegmentationModel(part_num=part_num, normal_channel=normal_channel)
