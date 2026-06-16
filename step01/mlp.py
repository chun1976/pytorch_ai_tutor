#!/usr/bin/env python3
"""
Step 01: MLP 实现与教学
=====================
实现基础多层感知机（MLP），包含：
- 前向传播（Forward Pass）
- 反向传播（Backward Pass）
- 梯度可视化（可选）
- 完整训练流程（含损失曲线）

用法：
    python step01/mlp.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np


class MLP(nn.Module):
    """基础多层感知机（MLP）实现。"""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.layers(x)


def train_mlp(model, train_loader, test_loader, epochs=50):
    """训练 MLP 模型并可视化训练过程。"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    train_losses = []
    test_accuracies = []

    for epoch in range(1, epochs + 1):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # 测试阶段
        model.eval()
        test_acc = 0.0
        with torch.no_grad():
            for inputs, labels in test_loader:
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                test_acc += (predicted == labels).sum().item()
        test_acc /= len(test_loader.dataset)
        
        # 保存指标
        train_losses.append(train_loss)
        test_accuracies.append(test_acc)
        
        # 打印进度
        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Test Acc: {test_acc:.2f}%")

    return train_losses, test_accuracies


def visualize_training(train_losses, test_accuracies):
    """可视化训练过程。"""
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(test_accuracies, 'g-')
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig('step01_training_curve.png')
    print("训练曲线已保存为 'step01_training_curve.png'")


def main():
    # 生成示例数据
    X = torch.randn(1000, 2)
    y = (X[:, 0] > 0).long()
    
    # 创建数据集
    class CustomDataset(torch.utils.data.Dataset):
        def __init__(self, X, y):
            self.X = X
            self.y = y
        def __len__(self):
            return len(self.X)
        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]

    # 创建数据加载器
    train_dataset = CustomDataset(X[:800], y[:800])
    test_dataset = CustomDataset(X[800:], y[800:])
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32)

    # 初始化模型
    model = MLP(input_dim=2, hidden_dim=16, output_dim=2)
    print(model)

    # 训练模型
    train_losses, test_accuracies = train_mlp(model, train_loader, test_loader, epochs=50)

    # 可视化
    visualize_training(train_losses, test_accuracies)

    # 保存模型
    torch.save(model.state_dict(), 'step01_mlp.pth')
    print("模型已保存为 'step01_mlp.pth'")

if __name__ == "__main__":
    main()