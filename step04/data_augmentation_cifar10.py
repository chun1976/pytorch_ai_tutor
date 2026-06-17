#!/usr/bin/env python3
"""
Step 04 - CIFAR-10 数据加载与增强 Pipeline 演示
=================================================
替换 MNIST 为 CIFAR-10 数据集，演示标准的数据增强策略。

用法：
    python data_augmentation_cifar10.py [--epochs EPOCHS] [--batch-size N]
"""
from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def get_cifar10_loaders(batch_size: int = 128) -> tuple[DataLoader, DataLoader]:
    """下载 CIFAR-10 并返回训练集和测试集的 DataLoader。

    训练集增强：
        - RandomCrop(32, padding=4)
        - RandomHorizontalFlip(p=0.5)
        - ColorJitter(brightness=0.2, contrast=0.2)
        - Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])

    测试集：仅 Normalize。
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=train_transform,
    )
    test_set = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform,
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=1000, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    return train_loader, test_loader


def get_cifar10_loaders_no_aug(batch_size: int = 128) -> tuple[DataLoader, DataLoader]:
    """返回无增强的 CIFAR-10 DataLoader（用于 ablation 对比）。"""
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=test_transform,
    )
    test_set = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform,
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=1000, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    return train_loader, test_loader


class CIFAR10CNN(nn.Module):
    """轻量 CNN for CIFAR-10 (~2M params)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            nn.Dropout2d(0.25),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            nn.Dropout2d(0.25),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIFAR-10 data loading demo")
    parser.add_argument('--batch-size', type=int, default=128)
    args: Any = parser.parse_args()

    print("=" * 60)
    print("CIFAR-10 Data Loading Demo")
    print("=" * 60)

    train_loader, test_loader = get_cifar10_loaders(args.batch_size)

    # Verify data shapes
    data, target = next(iter(train_loader))
    print(f"Train batch shape: {data.shape}  |  Target shape: {target.shape}")
    print(f"Train samples: {len(train_loader.dataset)}  |  Test samples: {len(test_loader.dataset)}")

    # Verify model
    model = CIFAR10CNN()
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,}")

    # Quick forward pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    data = data.to(device)
    with torch.no_grad():
        output = model(data)
    print(f"Output shape: {output.shape}  |  Device: {device}")

    print("=" * 60)
    print("CIFAR-10 data loading verified successfully!")
