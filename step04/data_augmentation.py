#!/usr/bin/env python3
"""
Step 04 - 数据增强 Pipeline 演示
=================================
训练集和测试集使用不同的 transform pipeline。
演示如何在真实 MNIST 训练中使用数据增强提升泛化能力。

用法：
    python data_augmentation.py [--epochs EPOCHS] [--batch-size N]
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import sys


def get_transforms():
    """返回训练集和测试集的 transform pipeline。"""
    # 训练集：含数据增强
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(28, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # 测试集：确定性变换
    test_transform = transforms.Compose([
        transforms.Resize(28),
        transforms.CenterCrop(28),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    return train_transform, test_transform


class SimpleCNN(nn.Module):
    """简单的 CNN 用于测试数据增强的效果。"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def train_epoch(model, loader, criterion, optimizer, device):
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


def test_epoch(model, loader, criterion, device):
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
    parser = argparse.ArgumentParser(description="数据增强 Pipeline 演示")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=128, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 获取 transform pipeline
    train_transform, test_transform = get_transforms()
    print(f"\n训练集 transform: {train_transform}")
    print(f"测试集 transform: {test_transform}")

    # 加载 MNIST 数据集
    train_dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1000, shuffle=False,
        num_workers=2, pin_memory=True
    )

    print(f"\n训练集大小: {len(train_dataset)}, 测试集大小: {len(test_dataset)}")

    # 创建模型和数据增强版本
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"开始训练 {args.epochs} 个 epoch...\n")

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = test_epoch(model, test_loader, criterion, device)

        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% "
              f"| Test Loss: {test_loss:.4f} Acc: {test_acc*100:.1f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_acc": best_acc,
            }, "checkpoints/best_aug.pth")

    print(f"\n最佳测试准确率: {best_acc*100:.2f}%")


if __name__ == "__main__":
    main()
