import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureExtractor(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()

        # 定义下采样卷积层
        self.conv0 = nn.Sequential(
            nn.Conv3d(in_channels, 48, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(48),
            nn.ReLU(inplace=True)
        )

        self.conv1 = nn.Sequential(
            nn.Conv3d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(192),
            nn.ReLU(inplace=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(192, 384, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(384),
            nn.ReLU(inplace=True)
        )

        self.conv4 = nn.Sequential(
            nn.Conv3d(384, 768, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(768),
            nn.ReLU(inplace=True)
        )

        # 分类头（根据你的任务调整）
        self.fc = nn.Linear(768 * 3 * 3 * 3, 10)  # 示例：10分类

    def forward(self, x, return_features=True):
        # 前向传播，返回中间特征
        features = {}

        x0 = self.conv0(x)
        features['x0'] = x0

        x1 = self.conv1(x0)
        features['x1'] = x1

        x2 = self.conv2(x1)
        features['x2'] = x2

        x3 = self.conv3(x2)
        features['x3'] = x3

        x4 = self.conv4(x3)
        features['x4'] = x4

        # 分类部分
        x4_flat = x4.view(x4.size(0), -1)
        output = self.fc(x4_flat)

        if return_features:
            return output, features
        else:
            return output