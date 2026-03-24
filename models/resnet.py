"""
ResNet 模型实现（面向 CIFAR-10，输入尺寸 32x32）。

本文件提供：
- `ResidualBlock`：基本残差块
- `ResNet`：由若干残差块堆叠而成的 ResNet 主干
- `resnet18()`：ResNet-18 的具体配置
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    适用于 CIFAR 风格的残差块（2 层 3x3 conv）。

    当输入输出通道数不一致，或需要下采样（stride != 1）时，
    shortcut 分支会使用 1x1 conv + BN 来匹配维度。
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()

        # 第一层：3x3 conv，负责可能的下采样（由 stride 控制）
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)#批量归一化，用于加速训练，提高模型的泛化能力

        self.relu = nn.ReLU(inplace=True)#在原位进行计算，节省内存，提高计算效率
        
        # 第二层：3x3 conv，stride 固定为 1（空间分辨率不再变化）
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # shortcut：默认是恒等映射；若形状不匹配则使用投影（1x1 conv）
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 残差分支
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 相加并激活
        out = out + self.shortcut(residual)
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    """
    CIFAR-10 版 ResNet 主干。

    设计要点（对 32x32 图像常见的简化）：
    - 初始层使用 3x3 conv（不使用 ImageNet 那种 7x7）
    - 最后使用 AdaptiveAvgPool2d((1,1)) 做全局池化
    - 输出通过线性层映射到 `num_classes`
    """

    def __init__(
        self,
        block: type[ResidualBlock],
        num_blocks: list[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_channels = 64

        # stem（输入 3 通道 -> 64 通道）
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # 4 个 stage，对应 ResNet18 的 [2,2,2,2]
        self.layer1 = self._make_layer(block, out_channels=64, num_blocks=num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, out_channels=128, num_blocks=num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, out_channels=256, num_blocks=num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, out_channels=512, num_blocks=num_blocks[3], stride=2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(
        self,
        block: type[ResidualBlock],
        out_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        # 第一个 block 负责下采样（stride），后续 block 保持 stride=1
        strides = [stride] + [1] * (num_blocks - 1)
        layers: list[nn.Module] = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # 全局池化 -> (N, 512, 1, 1) -> (N, 512)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)

        # 分类 logits
        out = self.fc(out)
        return out


def resnet18(num_classes: int = 10) -> ResNet:
    """创建 ResNet-18 配置（[2,2,2,2] 残差块）。"""

    return ResNet(ResidualBlock, [2, 2, 2, 2], num_classes=num_classes)

