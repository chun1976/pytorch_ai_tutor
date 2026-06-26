#!/usr/bin/env python3
"""
Step 01: MLP 实现与教学（教学注释版）
=====================================
从零实现多层感知机（MLP），理解 PyTorch 核心训练闭环。

本文件是 mlp.py 的教学注释版，保留了完全相同的代码逻辑，
仅在关键位置添加了详细的中文解释。
"""
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np


'''
1. 为什么继承 nn.Module？
   nn.Module 是 PyTorch 中所有神经网络模块的基类。
   继承它之后，我们可以：
   - 使用 self.layers 自动注册子模块
   - 调用 .parameters() 获取所有可学习参数
   - 调用 .to(device) 移动到 GPU
   - 调用 .train() / .eval() 切换训练/推理模式
'''
class MLP(nn.Module):
    """基础多层感知机（MLP）实现。"""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        '''
        2. 为什么用 nn.Sequential？
           nn.Sequential 是一个按顺序执行层的容器。
           优点：代码简洁，不需要在 forward 中手动写每一层；
           自动处理前向传播（x -> layer1 -> layer2 -> output）；
           适合线性流水线结构（如 MLP）。
        '''
        self.layers = nn.Sequential(
            '''
            3. nn.Linear(input_dim, hidden_dim) 的含义
               - input_dim：输入特征的维度（本例中为 2）
               - hidden_dim：隐藏层的神经元数量（本例中为 16）
               - 等价于：output = input @ weight.T + bias
               - weight 的形状为 (hidden_dim, input_dim)，bias 为 (hidden_dim,)
               - 这些参数会被 PyTorch 自动追踪，用于反向传播
            ''',
            nn.Linear(input_dim, hidden_dim),
            '''
            4. nn.ReLU() -- 激活函数
               ReLU(x) = max(0, x)
               作用：引入非线性；计算快；缓解梯度消失（正区间的梯度恒为 1）。
            ''',
            nn.ReLU(),
            '''
            5. 输出层 nn.Linear(hidden_dim, output_dim)
               注意：输出层后面没有 ReLU！
               因为这是分类任务，我们需要原始的 logits（未归一化的分数），
               后面的 CrossEntropyLoss 会自动处理。
            ''',
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        '''
        6. forward 方法 -- 定义前向传播逻辑
           在 PyTorch 中，当你调用 model(input) 时，
           框架会自动调用 model.forward(input)。
           所以 forward 定义了"输入 -> 输出"的计算过程。
        '''
        return self.layers(x)


def train_mlp(model, train_loader, test_loader, epochs=50):
    """训练 MLP 模型并可视化训练过程。"""
    '''
    7. 损失函数 -- nn.CrossEntropyLoss
       CrossEntropyLoss = LogSoftmax + NLLLoss
       注意：它接受的是 logits（未归一化的分数），不是概率！
       如果你手动加了 softmax，会导致"双重 Softmax"，训练失败。
    '''
    criterion = nn.CrossEntropyLoss()
    '''
    8. 优化器 -- SGD（随机梯度下降）
       SGD 是最基础的优化器。
       lr=0.01 是学习率，控制每次参数更新的步长。
       学习率太大 -> 训练发散；太小 -> 训练太慢。
    '''
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    train_losses = []
    test_accuracies = []

    for epoch in range(1, epochs + 1):
        '''
        9. model.train() -- 切换到训练模式
           这会启用 Dropout 和 BatchNorm 的训练行为。
           虽然本例中没有 Dropout/BatchNorm，但这是一个好习惯。
        '''
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            '''
            10. 训练循环的四个步骤（核心！）：
                
                步骤1: optimizer.zero_grad()
                    清零上一个 batch 的梯度。
                    如果不清零，梯度会累积（通常不是我们想要的）。
                
                步骤2: outputs = model(inputs)
                    前向传播：输入数据经过模型，得到预测结果（logits）。
                
                步骤3: loss = criterion(outputs, labels)
                    计算损失：预测值和真实值之间的差距。
                
                步骤4: loss.backward()
                    反向传播：从损失出发，沿计算图反向传播，
                    自动计算每个参数的梯度（存储在 .grad 属性中）。
                
                步骤5: optimizer.step()
                    参数更新：根据梯度和学习率更新模型参数。
                    SGD 的更新公式：weight = weight - lr * grad
            '''
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        '''
        11. model.eval() -- 切换到推理模式
            这会禁用 Dropout 和 BatchNorm 的训练行为。
            在推理时，我们不希望随机性影响结果。
        '''
        model.eval()
        test_acc = 0.0
        with torch.no_grad():
            '''
            12. torch.no_grad() -- 禁用梯度计算
                在测试/推理时，我们不需要反向传播，
                所以用 no_grad 可以：
                - 节省显存（不保存计算图）
                - 加快计算速度（不计算梯度）
            '''
            for inputs, labels in test_loader:
                outputs = model(inputs)
                '''
                13. torch.max(outputs, 1)
                    outputs 的形状是 (batch_size, num_classes)
                    dim=1 表示在类别维度上取最大值
                    返回值：(values, indices)
                    我们只需要 indices（预测的类别）
                '''
                _, predicted = torch.max(outputs, 1)
                test_acc += (predicted == labels).sum().item()
        test_acc /= len(test_loader.dataset)
        
        train_losses.append(train_loss)
        test_accuracies.append(test_acc)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Test Acc: {test_acc:.2f}%")

    return train_losses, test_accuracies


def visualize_training(train_losses, test_accuracies):
    """可视化训练过程。"""
    '''
    14. 可视化训练曲线
        训练曲线是诊断模型训练状态的重要工具：
        - 损失持续下降 -> 正常训练
        - 损失震荡 -> 学习率可能太大
        - 损失不变 -> 学习率可能太小或模型有问题
        - 训练损失低但测试损失高 -> 过拟合
    '''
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
    '''
    15. 主函数 -- 完整训练流程
        这里我们先生成一个简化的示例数据集（不是 MNIST），
        因为 step01 的重点是理解 MLP 的基本结构。
        MNIST 的实际数据加载在 mlp_tutorial.py 中演示。
    '''
    # 生成示例数据：2 维高斯分布，按 x[0] > 0 分为两类
    X = torch.randn(1000, 2)
    y = (X[:, 0] > 0).long()
    
    # 创建数据集
    class CustomDataset(torch.utils.data.Dataset):
        '''
        16. 自定义 Dataset
            PyTorch 的数据集需要实现三个方法：
            - __init__: 初始化数据
            - __len__: 返回数据集大小
            - __getitem__: 根据索引返回样本
        '''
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
