import torch
import torch.nn as nn
import torch.nn.functional as F
from point.models.pointnet2_utils import square_distance, index_points, farthest_point_sample, query_ball_point


class TransformerBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv_q = nn.Conv2d(d_model, d_model, 1)
        self.conv_k = nn.Conv2d(d_model, d_model, 1)
        self.conv_v = nn.Conv2d(d_model, d_model, 1)

        self.pos_mlp = nn.Sequential(
            nn.Conv2d(3, d_model, 1),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, 1)
        )

        self.attn_mlp = nn.Sequential(
            nn.Conv2d(d_model, d_model, 1),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, 1)
        )

        self.linear = nn.Conv2d(d_model, d_model, 1)

        self.norm = nn.GroupNorm(num_groups=min(8, d_model), num_channels=d_model)

    def forward(self, x, pos, return_attention=False):
        q = self.conv_q(x)
        k = self.conv_k(x)
        v = self.conv_v(x)

        pos_enc = self.pos_mlp(pos)

        attn = self.attn_mlp(q - k + pos_enc)
        attn = F.softmax(attn, dim=-1)

        out = self.linear(attn * (v + pos_enc))

        out = out + x

        B, C, N, K = out.shape
        out = self.norm(out.view(B, C, -1)).view(B, C, N, K)

        if return_attention:
            return out, attn
        return out


class PointTransformerLayer(nn.Module):
    def __init__(self, sample_ratio, nsample_list, in_channel, out_channel):
        super().__init__()
        self.sample_ratio = sample_ratio

        if isinstance(nsample_list, int):
            nsample_list = [nsample_list]
        self.nsample_list = nsample_list
        self.num_scales = len(nsample_list)

        self.transformers = nn.ModuleList([
            TransformerBlock(d_model=out_channel) for _ in nsample_list
        ])

        self.convs1 = nn.ModuleList([
            nn.Conv2d(in_channel, out_channel // 2, 1) for _ in nsample_list
        ])
        self.convs2 = nn.ModuleList([
            nn.Conv2d(out_channel // 2, out_channel, 1) for _ in nsample_list
        ])
        self.bns1 = nn.ModuleList([
            nn.BatchNorm2d(out_channel // 2) for _ in nsample_list
        ])
        self.bns2 = nn.ModuleList([
            nn.BatchNorm2d(out_channel) for _ in nsample_list
        ])

        if self.num_scales > 1:
            self.fusion_conv = nn.Sequential(
                nn.Conv1d(out_channel * self.num_scales, out_channel, 1),
                nn.BatchNorm1d(out_channel),
                nn.ReLU()
            )

    def _group_points(self, xyz, new_xyz, points, nsample, npoint):
        dists = square_distance(new_xyz, xyz)
        knn_idx = dists.topk(k=nsample, dim=-1, largest=False)[1]

        grouped_xyz = index_points(xyz, knn_idx)
        grouped_xyz -= new_xyz.view(xyz.shape[0], npoint, 1, -1)

        if points is not None:
            grouped_points = index_points(points, knn_idx)
            grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
        else:
            grouped_points = grouped_xyz

        grouped_points = grouped_points.permute(0, 3, 1, 2)
        relative_xyz   = grouped_xyz.permute(0, 3, 1, 2)
        return grouped_points, relative_xyz

    def forward(self, xyz, points, return_attention=False):
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        npoint = max(32, int(xyz.shape[1] * self.sample_ratio))

        fps_idx = farthest_point_sample(xyz, npoint)
        new_xyz = index_points(xyz, fps_idx)

        scale_outputs = []
        attn_maps = []

        for i, (nsample, transformer, conv1, conv2, bn1, bn2) in enumerate(
            zip(self.nsample_list, self.transformers,
                self.convs1, self.convs2, self.bns1, self.bns2)
        ):
            grouped_points, relative_xyz = self._group_points(
                xyz, new_xyz, points, nsample, npoint
            )

            feat = F.relu(bn1(conv1(grouped_points)))
            feat = F.relu(bn2(conv2(feat)))

            if return_attention:
                feat, attn = transformer(feat, relative_xyz, return_attention=True)
                attn_maps.append(attn)
            else:
                feat = transformer(feat, relative_xyz, return_attention=False)

            scale_out = torch.max(feat, dim=-1)[0]
            scale_outputs.append(scale_out)

        if self.num_scales > 1:
            fused = torch.cat(scale_outputs, dim=1)
            new_points = self.fusion_conv(fused)
        else:
            new_points = scale_outputs[0]

        new_xyz = new_xyz.permute(0, 2, 1)

        if return_attention:
            return new_xyz, new_points, attn_maps[0]
        return new_xyz, new_points


class FeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()

        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)

        dists = square_distance(xyz1, xyz2)
        dists, idx = dists.sort(dim=-1)
        dists, idx = dists[:, :, :3], idx[:, :, :3]

        dist_recip = 1.0 / (dists + 1e-8)
        norm = torch.sum(dist_recip, dim=2, keepdim=True)
        weight = dist_recip / norm

        interpolated_points = torch.zeros(
            points2.shape[0], points2.shape[1], xyz1.shape[1],
            device=points2.device
        )

        points2_t = points2.permute(0, 2, 1)
        for i in range(3):
            points_select = index_points(points2_t, idx[:, :, i]).permute(0, 2, 1)
            weight_select = weight[:, :, i].unsqueeze(1)
            interpolated_points += points_select * weight_select

        if points1 is not None:
            new_points = torch.cat([interpolated_points, points1], dim=1)
        else:
            new_points = interpolated_points

        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))

        return new_points


class SegmentationModel(nn.Module):
    def __init__(self, part_num=2, normal_channel=True, nsample_list=[16, 32]):
        super(SegmentationModel, self).__init__()
        self.part_num = part_num
        self.normal_channel = normal_channel
        in_channel = 6 if normal_channel else 3

        self.sa1 = PointTransformerLayer(
            sample_ratio=0.5,
            nsample_list=nsample_list,
            in_channel=in_channel,
            out_channel=128
        )
        self.sa2 = PointTransformerLayer(
            sample_ratio=0.25,
            nsample_list=nsample_list,
            in_channel=128 + 3,
            out_channel=256
        )
        self.sa3 = PointTransformerLayer(
            sample_ratio=0.25,
            nsample_list=nsample_list,
            in_channel=256 + 3,
            out_channel=512
        )

        self.fp3 = FeaturePropagation(512 + 256, [256, 256])
        self.fp2 = FeaturePropagation(256 + 128, [256, 128])
        self.fp1 = FeaturePropagation(128 + in_channel, [128, 128])

        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1   = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, part_num, 1)

    def forward(self, xyz, label=None, return_attention=False):
        B, _, _ = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz  = xyz[:, :3, :]
        else:
            norm = None

        l0_xyz    = xyz
        l0_points = norm

        if return_attention:
            l1_xyz, l1_points, attn1 = self.sa1(l0_xyz, l0_points, return_attention=True)
            l2_xyz, l2_points, attn2 = self.sa2(l1_xyz, l1_points, return_attention=True)
            l3_xyz, l3_points, attn3 = self.sa3(l2_xyz, l2_points, return_attention=True)
            attention_maps = {'sa1': attn1, 'sa2': attn2, 'sa3': attn3}
            xyz_coords     = {'sa1': l1_xyz, 'sa2': l2_xyz, 'sa3': l3_xyz}
        else:
            l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
            l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
            l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
            attention_maps = None
            xyz_coords     = None

        encoder_features = l3_points

        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(
            l0_xyz, l1_xyz,
            torch.cat([l0_xyz, l0_points], dim=1) if l0_points is not None else l0_xyz,
            l1_points
        )

        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        x = self.conv2(x)
        x = F.log_softmax(x, dim=1)
        x = x.permute(0, 2, 1)

        if return_attention:
            return x, encoder_features, attention_maps, xyz_coords
        return x, encoder_features

    def get_encoder(self):
        return SegmentationEncoder(
            sa1=self.sa1, sa2=self.sa2, sa3=self.sa3,
            normal_channel=self.normal_channel
        )


class SegmentationEncoder(nn.Module):
    def __init__(self, sa1, sa2, sa3, normal_channel=True):
        super(SegmentationEncoder, self).__init__()
        self.normal_channel = normal_channel
        self.sa1 = sa1
        self.sa2 = sa2
        self.sa3 = sa3

    def forward(self, xyz, return_attention=False):
        B, _, _ = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz  = xyz[:, :3, :]
        else:
            norm = None

        if return_attention:
            l1_xyz, l1_points, attn1 = self.sa1(xyz, norm, return_attention=True)
            l2_xyz, l2_points, attn2 = self.sa2(l1_xyz, l1_points, return_attention=True)
            l3_xyz, l3_points, attn3 = self.sa3(l2_xyz, l2_points, return_attention=True)
            attention_maps = {'sa1': attn1, 'sa2': attn2, 'sa3': attn3}
            xyz_coords     = {'sa1': l1_xyz, 'sa2': l2_xyz, 'sa3': l3_xyz}
            return l3_points, l3_xyz, attention_maps, xyz_coords
        else:
            l1_xyz, l1_points = self.sa1(xyz, norm)
            l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
            l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
            return l3_points, l3_xyz
