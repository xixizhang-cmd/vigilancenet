import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

torch.set_default_dtype(torch.float32)


def _init_weights(m):
    """初始化线性层和层归一化层的权重和偏置"""
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


class DepthwiseSeparableConv1d(nn.Module):
    """深度可分离卷积"""

    def __init__(self, in_channels=21, out_channels=21, kernel_size=3):
        super(DepthwiseSeparableConv1d, self).__init__()
        padding = (kernel_size - 1) // 2
        self.depthwise = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, groups=in_channels,
                                   padding=padding)

    def forward(self, x):
        x = self.depthwise(x)
        return x


class SAFMModule(nn.Module):
    """空间自适应特征调制"""

    def __init__(self):
        super(SAFMModule, self).__init__()
        self.conv1 = DepthwiseSeparableConv1d(21, 21, 3)
        self.conv2 = DepthwiseSeparableConv1d(21, 21, 3)
        self.conv3 = DepthwiseSeparableConv1d(21, 21, 3)
        self.conv11 = nn.Conv1d(in_channels=63, out_channels=63, kernel_size=1)

    def forward(self, x):
        xx = x
        channels_value = x.shape[1]
        split_size = channels_value // 3
        x1, x2, x3 = torch.split(x, split_size, dim=1)
        x1 = F.interpolate(x1, size=12, mode='linear', align_corners=False)
        x2 = F.interpolate(x2, size=6, mode='linear', align_corners=False)
        x1 = self.conv1(x1)
        x2 = self.conv2(x2)
        x3 = self.conv3(x3)
        x1 = F.interpolate(x1, size=25, mode='linear', align_corners=False)
        x2 = F.interpolate(x2, size=25, mode='linear', align_corners=False)
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.conv11(x)
        x = F.gelu(x)
        """x.shape:[64, 63, 25]"""
        return (x * xx + xx)


class EEGFeatureExtractor(nn.Module):
    """"EEG特征提取"""

    def __init__(self, n_channels=6):
        super(EEGFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=3, padding=1)
        self.conv11 = nn.Conv1d(32, 63, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(63)
        self.safm1 = SAFMModule()
        self.conv2 = nn.Conv1d(63, 63, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(63)
        self.safm2 = SAFMModule()
        self.conv3 = nn.Conv1d(63, 63, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(63)
        self.safm3 = SAFMModule()
        self.conv4 = nn.Conv1d(63, 80, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(80)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(self.conv11(x))
        """第一层SAFM"""
        x = self.safm1(x)
        x = self.bn2(self.conv2(x))
        """第二层SAFM"""
        x = self.safm2(x)
        x = self.bn3(self.conv3(x))
        """第三层SAFM"""
        x = self.safm3(x)
        x = self.bn4(self.conv4(x))
        return x


class Regression(nn.Module):
    """ 回归预测 """

    def __init__(self):
        super(Regression, self).__init__()
        self.norm = nn.LayerNorm(normalized_shape=80)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.predict = nn.Linear(80, 1)

    def forward(self, x):
        # x dimension: [batch_size, C, N]
        x = x.transpose(1, 2)
        out = self.norm(x)
        out = self.avgpool(out.transpose(1, 2))
        out = torch.flatten(out, 1)
        out = (torch.tanh(self.predict(out)) + 1) / 2
        out = out.squeeze(-1)  # Remove last dimension: (batch_size, 1) -> (batch_size,)
        return out


class VigilanceNet(nn.Module):
    def __init__(
            self,
            n_channels=6,
            hidden_size=80,
            num_heads=4,
            ffn_dim=320,
            attn_drop=0.0,
            proj_drop=0.0,
            feed_drop=0.0,
    ):
        super(VigilanceNet, self).__init__()


        self.eegfeature = EEGFeatureExtractor(n_channels=n_channels)

        self.predict = Regression()

        self.apply(_init_weights)

    def forward(self, x1):
        # x1 is EEG feature, with dimension [batch_size, channels, freq_bands]
        x = self.eegfeature(x1)

        out = self.predict(x)

        # print("out", out.shape)
        return out
