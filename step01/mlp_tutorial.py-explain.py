# Step 01: MLP 实现与 MNIST 训练教程（教学注释版）
# ================================================
# 从零实现多层感知机（MLP），理解 PyTorch 核心训练闭环。
#
# 本文件是 mlp_tutorial.py 的教学注释版，保留了完全相同的代码逻辑，
# 仅在关键位置添加了详细的中文解释（使用 ''' 块注释）。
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
'''
1. 数据预处理的重要性
   机器学习的第一步永远是数据处理。原始数据需要经过转换才能被模型使用。
   MNIST 图像是 28×28 的灰度图，像素值为 0-255 的整数。
   我们需要将其转换为浮点张量并标准化。
'''
'''
2. ToTensor() 的作用
   - 将 PIL 图像（0-255 uint8）转为 [0,1] 浮点张量
   - 自动将通道移到前面：(H,W) -> (C,H,W)
   - MNIST 是灰度图，所以形状从 (28,28) 变为 (1,28,28)
'''
'''
3. Normalize() 的作用
   - Z-Score 标准化：(x - mean) / std
   - MNIST 的全局均值 mu=0.1307 和标准差 sigma=0.3081 是官方统计值
   - 标准化后数据近似 N(0,1)，加速模型收敛
   - 如果不标准化，梯度会很大，训练不稳定
'''
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# ============================================================
# 2. 数据加载
# ============================================================
'''
4. torchvision.datasets.MNIST
   - root='./data'：数据集下载和存储路径
   - train=True/False：加载训练集或测试集
   - download=True：如果数据不存在则自动下载
   - transform：应用于每张图像的变换
'''
'''
5. MNIST 数据集规模
   - 训练集：60,000 张 28x28 灰度图（0-9）
   - 测试集：10,000 张 28x28 灰度图
   - 共 10 个类别（数字 0 到 9）
'''
'''
6. DataLoader 的关键参数
   - batch_size：每批样本数，影响训练速度和显存占用
   - shuffle：训练集打乱，防止模型记住数据顺序
   - num_workers：多进程数据加载（=0 表示主进程加载）
   - pin_memory：锁页内存，加速 CPU 到 GPU 的数据传输
'''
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
'''
7. MLP（多层感知机）的结构
   Flatten(28x28) -> Linear(784, 512) -> ReLU -> Linear(512, 256) -> ReLU -> Linear(256, 10)
   
   设计要点：
   - 输出层不使用 softmax，因为 nn.CrossEntropyLoss 内部自动包含 LogSoftmax
   - 隐藏层用 ReLU：计算快、缓解梯度消失、稀疏激活
   - 512->256 的"金字塔"结构：逐层压缩，减少参数量
   - 对 MNIST 而言，2 个隐藏层足够；更深/更宽容易过拟合
'''
class MLP(nn.Module):
    """多层感知机（Multi-Layer Perceptron）用于图像分类。"""

    def __init__(self, input_dim=784, hidden_dim=512, num_classes=10):
        super().__init__()
        self.flat = nn.Flatten()                    # (B,1,28,28) -> (B,784)
        self.fc1 = nn.Linear(input_dim, hidden_dim)  # 784 -> 512
        self.fc2 = nn.Linear(hidden_dim, 256)        # 512 -> 256
        self.fc3 = nn.Linear(256, num_classes)        # 256 -> 10（输出 logits）
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flat(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)  # 返回 logits（不经过 softmax）


# ============================================================
# 4. 训练与评估
# ============================================================
'''
8. 训练循环的核心四步（PyTorch 中最重要的模式）：
   
   步骤 1: optimizer.zero_grad()
       清零上一个 batch 的梯度。
       PyTorch 默认会累加梯度，所以每次前向传播前必须清零。
   
   步骤 2: output = model(data)
       前向传播：输入数据经过模型的所有层，得到预测结果（logits）。
   
   步骤 3: loss = criterion(output, target)
       计算损失函数：预测值和真实值之间的差距。
       CrossEntropyLoss = LogSoftmax + NLLLoss
   
   步骤 4: loss.backward()
       反向传播：从损失出发，沿计算图反向传播，
       自动计算每个参数的梯度（存储在 .grad 属性中）。
   
   步骤 5: optimizer.step()
       参数更新：根据梯度和学习率更新模型参数。
       SGD: weight = weight - lr * grad
       Adam: 自适应学习率的二阶矩估计
'''
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个 epoch：前向 -> 损失 -> 反向 -> 更新。"""
    '''
    9. model.train()
       切换到训练模式。这会启用 Dropout 和 BatchNorm 的训练行为。
       虽然本 MLP 没有 Dropout/BatchNorm，但这是一个好习惯。
    '''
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


'''
10. 评估（测试）循环
    与训练循环的区别：
    - 使用 model.eval() 切换到推理模式
    - 使用 torch.no_grad() 禁用梯度计算（节省显存和计算）
    - 只统计正确率，不计算损失
'''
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


'''
11. 完整训练流程
    包括：设备选择、模型/损失/优化器初始化、训练循环、
    模型保存、计时。
'''
def run_training(args):
    """完整训练流程。"""
    '''
    12. 设备选择
        优先使用 CUDA（GPU），如果没有则回退到 CPU。
        GPU 训练速度比 CPU 快 10-100 倍，但对于 MNIST 这种小数据集，
        CPU 也能在可接受的时间内完成训练。
    '''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"训练集: {len(train_set)} 条 | 测试集: {len(test_set)} 条")

    # 模型、损失函数、优化器
    model = MLP().to(device)
    '''
    13. CrossEntropyLoss
        这是 PyTorch 中多分类任务的标准损失函数。
        它内部包含了 LogSoftmax，所以模型的输出层不需要加 softmax。
        如果手动加了 softmax，会导致"双重 Softmax"，训练失败。
    '''
    criterion = nn.CrossEntropyLoss()
    '''
    14. Adam 优化器
        Adam = Adaptive Moment Estimation
        结合了 Momentum（动量）和 RMSProp（自适应学习率）的优点。
        默认参数：beta1=0.9, beta2=0.999, eps=1e-8
        对学习率不敏感，是大多数情况下的首选优化器。
    '''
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

        '''
        15. 保存最佳模型
            只有当当前准确率超过历史最佳时才保存。
            这样我们总是保留最好的模型，而不是最后一个。
        '''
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
'''
16. argparse — 命令行参数解析
    允许用户通过命令行传递参数，而不需要修改代码。
    --epochs：训练轮数，默认 15
    --lr：学习率，默认 1e-3
    --batch-size：批次大小，默认 64
'''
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
