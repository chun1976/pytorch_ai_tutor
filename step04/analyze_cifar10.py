#!/usr/bin/env python3
"""
Step 04 - CIFAR-10 Augmentation Benchmark
==========================================
对比数据增强对 CIFAR-10 CNN 模型性能的影响。

用法：
    python analyze_cifar10.py [--epochs EPOCHS] [--batch-size N]
"""
from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from data_augmentation_cifar10 import CIFAR10CNN, get_cifar10_loaders, get_cifar10_loaders_no_aug


def train_epoch(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """训练一个 epoch。返回 (loss, accuracy)."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    total_loss = 0.0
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


def test_epoch(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """测试一个 epoch。返回 (loss, accuracy)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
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


def run_experiment(
    label: str,
    epochs: int,
    batch_size: int,
    use_augmentation: bool,
) -> dict[str, Any]:
    """运行一次完整的训练实验."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if use_augmentation:
        train_loader, test_loader = get_cifar10_loaders(batch_size)
    else:
        train_loader, test_loader = get_cifar10_loaders_no_aug(batch_size)

    model = CIFAR10CNN().to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {params:,}")

    best_acc = 0.0
    test_acc: float = 0.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, device)
        test_loss, test_acc = test_epoch(model, test_loader, device)

        if test_acc > best_acc:
            best_acc = test_acc

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f} | "
                f"Best: {best_acc:.4f}"
            )

    print(f"\n  {label} → Best Test Accuracy: {best_acc:.4f} ({best_acc * 100:.2f}%)")
    return {
        "label": label,
        "best_acc": best_acc,
        "best_acc_pct": best_acc * 100,
        "final_acc": test_acc,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIFAR-10 Augmentation Benchmark")
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    args: Any = parser.parse_args()

    print("=" * 70)
    print("CIFAR-10 Augmentation Benchmark")
    print("=" * 70)
    print(f"  Epochs: {args.epochs}  |  Batch size: {args.batch_size}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    print("=" * 70)

    results: list[dict[str, float]] = []

    # Experiment 1: No augmentation
    results.append(run_experiment(
        "No Augmentation",
        args.epochs,
        args.batch_size,
        use_augmentation=False,
    ))

    # Experiment 2: With augmentation
    results.append(run_experiment(
        "With Augmentation",
        args.epochs,
        args.batch_size,
        use_augmentation=True,
    ))

    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    for r in results:
        print(f"  {r['label']:25s} → Best: {r['best_acc_pct']:.2f}%")

    # Show improvement
    no_aug = results[0]["best_acc_pct"]
    with_aug = results[1]["best_acc_pct"]
    improvement = with_aug - no_aug
    print(f"\n  Improvement from augmentation: {improvement:+.2f}%")
    print("=" * 70)
