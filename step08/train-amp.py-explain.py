#!/usr/bin/env python3
"""
Step 08 - 混合精度训练（AMP）（教学注释版）
============================================
使用 torch.cuda.amp 实现 FP16 混合精度训练。
- autocast: 自动选择 FP16/FP32 操作
- GradScaler: 防止 FP16 梯度下溢

用法：
    # CUDA 环境（推荐）：
    python train-amp.py [--epochs EPOCHS] [--batch-size N]

    # CPU 环境（仅演示推理流程，AMP 自动禁用）：
    python train-amp.py --epochs 2 --batch-size 512

注意：
    需要 PyTorch >= 1.6（torch.cuda.amp）。
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import datetime
from pathlib import Path

from model import LargeViT


def train_one_epoch_amp(model, train_loader, criterion, optimizer,
                        scaler, device, use_amp):
    '''
    1. AMP 训练循环
       使用混合精度训练可以：
       - 减少显存占用约 50%（FP16 参数 vs FP32）
       - 加快训练速度（GPU TensorCore 在 FP16 下更快）
       - 对准确率几乎没有影响（现代框架自动处理数值稳定性）
    '''
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()

        if use_amp:
            '''
            2. torch.autocast
               autocast 上下文管理器自动选择操作的数据类型：
               - 卷积、矩阵乘法：使用 FP16（TensorCore 加速）
               - LayerNorm、softmax：使用 FP32（数值稳定性要求高）
               - 损失计算：使用 FP32
               
               你不需要手动指定哪些操作用 FP16，哪些用 FP32，
               PyTorch 会自动处理。
            '''
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                output = model(data)
                loss = criterion(output, target)

            '''
            3. GradScaler
               FP16 的数值范围比 FP32 小得多（~65504 vs ~1.7e308）。
               当梯度值很小时，FP16 会发生下溢（变为 0）。
               
               GradScaler 的工作原理：
               - 正向传播前，将损失乘以一个缩放因子（scale）
               - 反向传播后，梯度也被放大
               - 参数更新前，将梯度缩放回正常范围
               - 如果检测到 inf/nan，跳过本次更新并增大 scale
               
               这确保了小梯度不会被 FP16 的下溢丢失。
            '''
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # CPU 回退：标准 FP32 训练
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += len(data)

    return total_loss / len(train_loader), correct / total


def test_epoch(model, test_loader, criterion, device):
    """测试一个 epoch。"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += len(data)

    return total_loss / len(test_loader), correct / total


def main():
    parser = argparse.ArgumentParser(description="AMP 混合精度训练")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # 数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_set = torchvision.datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=4)

    # 模型
    model = LargeViT().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    print(f"Model size (FP32): {param_count * 4 / 1e6:.1f} MB")

    '''
    4. 创建 GradScaler
       只在 CUDA 可用时创建。
       CPU 不支持 FP16，所以 use_amp=False。
    '''
    use_amp = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"\n开始 AMP 训练 {args.epochs} epochs...\n")

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch_amp(
            model, train_loader, criterion, optimizer, scaler, device,
            use_amp
        )
        test_loss, test_acc = test_epoch(model, test_loader, criterion, device)

        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc*100:.1f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            Path("checkpoints").mkdir(exist_ok=True)
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "test_acc": best_acc,
            }, "checkpoints/best.pt")

    print(f"\n最佳测试准确率: {best_acc*100:.2f}%")


if __name__ == "__main__":
    main()
