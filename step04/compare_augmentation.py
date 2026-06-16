#!/usr/bin/env python3
"""
Step 04 - 数据增强效果对比
===========================
在同一数据集上，对比"无增强"和"有增强"两种 transform 的效果。
验证数据增强对模型泛化能力的提升。

用法：
    python compare_augmentation.py [--epochs EPOCHS]
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import sys


class SimpleMLP(nn.Module):
    """简单 MLP 用于对比实验（保证公平比较）。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def get_no_aug_transform():
    """无数据增强的 transform（基准）。"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


def get_aug_transform():
    """含数据增强的 transform。"""
    return transforms.Compose([
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch。"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += len(data)

    return total_loss / len(loader), correct / total


def test_one_epoch(model, loader, criterion, device):
    """测试一个 epoch。"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += len(data)

    return total_loss / len(loader), correct / total


def main():
    parser = argparse.ArgumentParser(description="数据增强效果对比")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # 准备数据集
    no_aug_transform = get_no_aug_transform()
    aug_transform = get_aug_transform()

    print("-" * 60)
    print("实验设置：同一模型（SimpleMLP），相同数据，不同 transform")
    print("-" * 60)

    # 无增强版本
    print("\n【无数据增强】Transform:")
    print(f"  {no_aug_transform}")

    train_no_aug = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=no_aug_transform
    )
    test_no_aug = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=no_aug_transform
    )

    loader_no_aug = DataLoader(
        train_no_aug, batch_size=args.batch_size, shuffle=True, num_workers=2
    )
    test_loader_no_aug = DataLoader(
        test_no_aug, batch_size=1000, shuffle=False, num_workers=2
    )

    # 有增强版本
    print("\n【有数据增强】Transform:")
    print(f"  {aug_transform}")

    train_aug = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=aug_transform
    )
    test_aug = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=no_aug_transform  # 测试集不变
    )

    loader_aug = DataLoader(
        train_aug, batch_size=args.batch_size, shuffle=True, num_workers=2
    )
    test_loader_aug = DataLoader(
        test_aug, batch_size=1000, shuffle=False, num_workers=2
    )

    # 训练和对比
    print("\n" + "=" * 60)
    print(f"{'Epoch':>5s} | {'无增强 Loss':>12s} {'Acc':>8s} | {'有增强 Loss':>12s} {'Acc':>8s}")
    print("=" * 60)

    best_no_aug_acc = 0.0
    best_aug_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        # 无增强
        model_no_aug = SimpleMLP().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer_no_aug = torch.optim.Adam(model_no_aug.parameters(), lr=args.lr)

        train_loss_na, train_acc_na = train_one_epoch(
            model_no_aug, loader_no_aug, criterion, optimizer_no_aug, device
        )
        _, test_acc_na = test_one_epoch(model_no_aug, test_loader_no_aug, criterion, device)

        # 有增强
        model_aug = SimpleMLP().to(device)
        optimizer_aug = torch.optim.Adam(model_aug.parameters(), lr=args.lr)

        train_loss_a, train_acc_a = train_one_epoch(
            model_aug, loader_aug, criterion, optimizer_aug, device
        )
        _, test_acc_a = test_one_epoch(model_aug, test_loader_aug, criterion, device)

        if test_acc_na > best_no_aug_acc:
            best_no_aug_acc = test_acc_na
        if test_acc_a > best_aug_acc:
            best_aug_acc = test_acc_a

        print(f"{epoch:>5d} | {train_loss_na:>10.4f} {train_acc_na*100:>7.1f}% | "
              f"{train_loss_a:>10.4f} {train_acc_a*100:>7.1f}%")

    print("-" * 60)
    print(f"最佳测试准确率: 无增强 {best_no_aug_acc*100:.2f}% | 有增强 {best_aug_acc*100:.2f}%")
    if best_aug_acc > best_no_aug_acc:
        print(f"数据增强提升了 {(best_aug_acc - best_no_aug_acc)*100:.2f}% 的测试准确率")
    else:
        print("在这个实验中，数据增强没有带来明显提升（MNIST 本身很简单）")
    print("=" * 60)

    print("\n结论：")
    print("  - 对于简单数据集（MNIST），数据增强效果有限")
    print("  - 对于复杂数据集（CIFAR-10/ImageNet），数据增强效果显著")
    print("  - 关键原则：训练集用增强，测试集保持原始分布")


if __name__ == "__main__":
    main()
