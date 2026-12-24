import torch
import torch.nn as nn
import torch.nn.functional as F
from point.models.pointnet2_utils import PointNetSetAbstractionMsg, PointNetSetAbstraction, PointNetFeaturePropagation


def feature_transform_regularizer(trans):
    d = trans.size()[1]
    I = torch.eye(d)[None, :, :]
    if trans.is_cuda:
        I = I.cuda()
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2)))
    return loss

class get_model(nn.Module):
    def __init__(self, part_num=2, normal_channel=True):
        super(get_model, self).__init__()

        in_channel = 3 if normal_channel else 0
        self.normal_channel = normal_channel
        self.part_num = part_num

        self.sa1 = PointNetSetAbstractionMsg(512, [0.1, 0.2, 0.4], [16, 32, 128], in_channel,
                                            [[32, 32, 64], [64, 64, 128], [64, 96, 128]])
        self.sa2 = PointNetSetAbstractionMsg(128, [0.2, 0.4, 0.8], [32, 64, 128], 320,
                                            [[64, 64, 128], [128, 128, 256], [128, 128, 256]])
        self.sa3 = PointNetSetAbstraction(None, None, None, 640 + 3, [256, 512, 1024], True)

        self.fp3 = PointNetFeaturePropagation(1664, [256, 256])
        self.fp2 = PointNetFeaturePropagation(576, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128 + in_channel + 1, [128, 128])

        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1   = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, part_num, 1)

        self.fstn = nn.Sequential(
            nn.Conv1d(320, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128*128, 1)
        )

    def forward(self, xyz, label):
        B, _, _ = xyz.shape

        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz  = xyz[:, :3, :]
        else:
            norm = None

        l0_xyz    = xyz
        l0_points = norm

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)

        trans_feat = self.fstn(l1_points).view(-1, 128, 128)

        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)

        label_one_hot = label.view(B, 1, 1).repeat(1, 1, l0_xyz.size(2))
        l0_in_points  = torch.cat([l0_points, label_one_hot], dim=1) if l0_points is not None else label_one_hot

        l0_points = self.fp1(l0_xyz, l1_xyz, l0_in_points, l1_points)

        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        x = self.conv2(x)
        x = x.transpose(2, 1).contiguous()
        x = F.log_softmax(x.view(-1, self.part_num), dim=-1)
        x = x.view(B, -1, self.part_num)

        return x, trans_feat

    def get_encoder(self):
        return PointNet2EncoderWrapper(
            sa1=self.sa1,
            sa2=self.sa2,
            sa3=self.sa3,
            normal_channel=self.normal_channel
        )


class PointNet2EncoderWrapper(nn.Module):
    def __init__(self, sa1, sa2, sa3, normal_channel=True):
        super(PointNet2EncoderWrapper, self).__init__()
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

        l0_xyz    = xyz
        l0_points = norm

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)

        if return_attention:
            return l3_points, l3_xyz, None, None
        return l3_points, l3_xyz
