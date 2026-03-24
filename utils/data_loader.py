"""
CIFAR-10 数据集与 DataLoader 构建。

本项目使用与 `代码.py` 一致的常见数据增强：
- 训练集：随机裁剪（32, padding=4）、随机水平翻转、颜色抖动
- 测试集：仅做 ToTensor + Normalize
"""

from __future__ import annotations

from typing import Tuple, List

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# CIFAR-10 标准归一化统计量
_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def get_loaders(
    batch_size: int = 256,
    num_workers: int = 4,
    data_dir: str = "./data",
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    构建训练/测试 DataLoader，并返回类别名称。

    Returns:
        (train_loader, test_loader, classes)
    """

    # 训练数据增强：让模型看到更多“相对平移/翻转/颜色变化”的样本
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ]
    )

    # 测试/验证：不做随机增强，保持输入可复现
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ]
    )

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=download,
        transform=transform_train,
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=download,
        transform=transform_test,
    )

    # 如果你在 Windows 上遇到 dataloader 卡住/慢，可以尝试把 num_workers 调小
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        # pin_memory 对 GPU 训练通常有益；这里保持与原始代码一致，直接开启
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    # CIFAR-10 类别顺序由 torchvision 内部定义并固定
    classes = train_dataset.classes
    return train_loader, test_loader, classes

