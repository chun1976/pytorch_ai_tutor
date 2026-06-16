# Step 01: MLP 实现与 MNIST 训练教程
# ====================================
# 从零实现多层感知机（MLP），理解 PyTorch 核心训练闭环。
#
# 学习目标：
#   1. 掌握 PyTorch 基本组件：Tensor、nn.Module、DataLoader、优化器
#   2. 理解前向传播 → 损失计算 → 反向传播 → 参数更新的完整流程
#   3. 完成 MNIST 手写数字分类，准确率 >97%
#
# 用法：
#   python mlp_tutorial.py
#   python mlp_tutorial.py --epochs 15 --lr 1e-3 --batch-size 64

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import time


# ============================================================
# 1. 数据预处理
# ============================================================
# ToTensor()：将 PIL 图像（0–255 uint8）转为 [0,1] 浮点张量，通道在前 (C,H,W)
# Normalize：Z-Score 标准化，用 MNIST 全局均值 μ=0.1307 和标准差 σ=0.3081
# 标准化后数据近似 N(0,1)，加速模型收敛
#
# 参考：http://yann.lecun.com/exdb/mnist/ （官方数据集地址）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# ============================================================
# 2. 数据加载
# ============================================================
# MNIST 训练集：60,000 张 28×28 灰度图（0-9）
# MNIST 测试集：10,000 张 28×28 灰度图
#
# DataLoader 关键参数：
#   batch_size：每批样本数，影响训练速度和显存
#   shuffle：训练集打乱，防止模型记住数据顺序
#   num_workers：多进程数据加载（=0 表示主进程）
#   pin_memory：锁页内存，加速 GPU 数据传输
#
# 常见错误：
#   | 错误 | 原因 | 解决 |
#   |------|------|------|
#   | CUDA OOM | 显存不足 | 减小 batch_size |
#   | 损失 NaN | 学习率过大 / 未归一化 | 检查 lr 和 Normalize |
#   | 优化器不更新 | 忘记 zero_grad() | 每个 batch 前清零梯度 |

train_set = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_set = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(
    train_set, batch_size=64, shuffle=True,
    num_workers=2, pin_memory=True
)
test_loader = DataLoader(
    test_set, batch_size=1000, shuffle=False,
    num_workers=2, pin_memory=True
)

# ============================================================
# 3. 模型定义
# ============================================================
# MLP 结构：
#   Flatten(28×28) → Linear(784, 512) → ReLU → Linear(512, 256) → ReLU → Linear(256, 10)
#
# 设计要点：
#   1. 输出层**不**用 softmax —— 因为 nn.CrossEntropyLoss 内部自动包含 LogSoftmax
#      手动加 softmax 会导致"双重 Softmax"，训练失败！
#   2. 隐藏层用 ReLU —— 计算快、缓解梯度消失、稀疏激活
#   3. 512→256 的"金字塔"结构 —— 逐层压缩，减少参数量
#   4. 对 MNIST 而言，2 个隐藏层足够；更深/更宽容易过拟合

class MLP(nn.Module):
    """多层感知机（Multi-Layer Perceptron）用于图像分类。"""

    def __init__(self, input_dim=784, hidden_dim=512, num_classes=10):
        super().__init__()
        self.flat = nn.Flatten()                    # (B,1,28,28) → (B,784)
        self.fc1 = nn.Linear(input_dim, hidden_dim)  # 784 → 512
        self.fc2 = nn.Linear(hidden_dim, 256)        # 512 → 256
        self.fc3 = nn.Linear(256, num_classes)        # 256 → 10（输出 logits）
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flat(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)  # 返回 logits（不经过 softmax）


# ============================================================
# 4. 训练与评估
# ============================================================
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个 epoch：前向 → 损失 → 反向 → 更新。"""
    model.train()
    total_loss = 0
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()              # 清零旧梯度
        output = model(data)               # 前向传播
        loss = criterion(output, target)   # 计算损失
        loss.backward()                    # 反向传播
        optimizer.step()                   # 更新参数

        total_loss += loss.item()
    return total_loss / len(train_loader)


def test(model, test_loader, device):
    """在测试集上评估准确率。"""
    model.eval()
    correct = 0
    with torch.no_grad():                   # 不计算梯度，节省显存
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)     # 取最高得分的类别
            correct += pred.eq(target).sum().item()
    acc = 100. * correct / len(test_loader.dataset)
    return acc


def run_training(args):
    """完整训练流程。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"训练集: {len(train_set)} 条 | 测试集: {len(test_set)} 条")

    # 模型、损失函数、优化器
    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    start_time = time.time()
    best_acc = 0.0

    print(f"\n开始训练 | Epochs={args.epochs} | LR={args.lr} | BatchSize={args.batch_size}\n")
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        acc = test(model, test_loader, device)
        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch:02d} | Loss: {loss:.4f} | Test Acc: {acc:.2f}% | "
              f"Time: {epoch_time:.1f}s")

        # 保存最佳模型
        if acc > best_acc:
            best_acc = acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'acc': acc,
                'args': vars(args),
            }, 'checkpoints/best_mlp.pth')

    elapsed = time.time() - start_time
    print(f"\n训练完成！最佳测试准确率: {best_acc:.2f}% | 总耗时: {elapsed:.1f}s")
    print(f"模型已保存: checkpoints/best_mlp.pth")


# ============================================================
# 5. 命令行入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 01: MLP 训练 MNIST")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数（默认 15）")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率（默认 1e-3）")
    parser.add_argument("--batch-size", type=int, default=64, help="批量大小（默认 64）")
    args = parser.parse_args()

    # 创建检查点目录
    import os
    os.makedirs("checkpoints", exist_ok=True)

    run_training(args)
