#!/usr/bin/env python3
"""
Step 04 - 数据增强 Pipeline 演示（教学注释版）
===============================================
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


'''
1. 为什么训练集和测试集需要不同的 transform？
   训练集使用随机数据增强（RandomResizedCrop, RandomFlip, RandomRotation），
   测试集使用确定性变换（Resize, CenterCrop）。
   
   原因：
   - 数据增强是一种正则化技术，通过人工增加训练数据的多样性来防止过拟合
   - 测试时需要确定性的结果，不能引入随机性
   - 如果在测试时也使用随机增强，每次评估的结果会不同，无法公平比较模型
'''
def get_transforms():
    """返回训练集和测试集的 transform pipeline。"""
    # 训练集：含数据增强
    '''
    2. 训练集 Transform Pipeline
       - RandomResizedCrop：随机裁剪到 28x28，模拟物体大小变化
       - RandomHorizontalFlip：50% 概率水平翻转，增加鲁棒性
       - RandomRotation：随机旋转 +/-10 度，处理书写倾斜
       - ToTensor：PIL 图像 -> [0,1] 浮点张量
       - Normalize：Z-Score 标准化到 N(0,1)
       
       重要：几何变换（RandomCrop, Flip, Rotation）必须在 ToTensor 之前！
       因为 PIL 图像支持几何变换，但 Tensor 不支持。
    '''
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(28, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # 测试集：确定性变换
    '''
    3. 测试集 Transform Pipeline
       - Resize + CenterCrop：确定性裁剪到 28x28
       - ToTensor + Normalize：与训练集相同
       
       测试集不使用任何随机变换，保证每次评估结果一致。
    '''
    test_transform = transforms.Compose([
        transforms.Resize(28),
        transforms.CenterCrop(28),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    return train_transform, test_transform


'''
4. SimpleCNN — 为什么用 CNN 而不是 MLP？
   在 step01 中我们用了 MLP（全连接网络），
   但 CNN 更适合图像处理，因为：
   - 卷积核可以捕捉局部空间模式（边缘、纹理等）
   - 权值共享：同一个卷积核在整个图像上滑动，参数更少
   - 平移不变性：无论物体在图像的哪个位置，都能被检测到
'''
class SimpleCNN(nn.Module):
    """简单的 CNN 用于测试数据增强的效果。"""
    def __init__(self):
        super().__init__()
        '''
        5. 卷积层部分（特征提取器）
           两层卷积 + 池化：
           Conv2d(1, 32, 3x3) -> ReLU -> MaxPool(2x2)
           Conv2d(32, 64, 3x3) -> ReLU -> MaxPool(2x2)
           
           尺寸变化：
           输入: 1 x 28 x 28
           Conv1 + Pool: 32 x 14 x 14
           Conv2 + Pool: 64 x 7 x 7
        '''
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        '''
        6. 分类器部分
           Flatten -> Linear(3136, 128) -> ReLU -> Dropout(0.5) -> Linear(128, 10)
           
           Dropout(0.5) 在训练中随机丢弃 50% 的神经元，
           是一种强大的正则化技术，防止过拟合。
        '''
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
    '''
    7. AdamW 优化器 + Weight Decay
       AdamW 是 Adam 的改进版本，weight decay 的处理更加正确。
       weight_decay=1e-4 也是一种正则化手段，
       通过惩罚大权重值来防止过拟合。
    '''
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
