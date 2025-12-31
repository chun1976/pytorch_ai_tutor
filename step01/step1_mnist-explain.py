# step1_mnist.py
import torch
# 神经网络模型
import torch.nn as nn
# 优化器，定义了如何利用梯度更新模型参数以最小化损失。例如optim.SGD（随机梯度下降）、optim.Adam（自适应学习率算法）等。
import torch.optim as optim
# 提供计算机视觉领域的经典模型（如ResNet）、数据集（如CIFAR-10）和图像变换工具。
import torchvision
# transforms：图像预处理管道（裁剪、翻转、归一化）。
import torchvision.transforms as transforms
'''
核心工具。它包装 Dataset，提供以下关键功能：
    批量生成 (batch_size)。
    数据打乱 (shuffle=True)。
    多进程并行加载 (num_workers>0，显著加速）。
    内存锁页 (pin_memory=True，加速GPU数据传输）。
'''
from torch.utils.data import DataLoader

# 1. 数据
# 将多个图像变换操作组合成一个可调用的预处理流程，自动应用于每一张加载的图像。
'''
1. transforms.ToTensor()
输入：PIL 图像（灰度图，尺寸 28×28，像素值 0–255）
输出：torch.Tensor，形状为 (C, H, W) = (1, 28, 28)
数值范围：将 [0, 255] 线性缩放到 [0.0, 1.0]
2. transforms.Normalize((0.1307,), (0.3081,))
这是对归一化（Z-Score 标准化）的操作。
参数说明：
(0.1307,)：MNIST 训练集所有像素的全局均值 μ
(0.3081,)：MNIST 训练集所有像素的全局标准差 σ
'''
transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.1307,), (0.3081,))
    ])
# 加载 MNIST 数据集
'''
🌐 一、MNIST 数据从哪里下载？
✅ 官方下载地址（由 PyTorch 内部调用）：
MNIST 数据集托管在 Yann LeCun 的个人主页（深度学习先驱，卷积神经网络奠基人之一）：

🔗 http://yann.lecun.com/exdb/mnist/

具体文件包括（共 4 个）：

train-images-idx3-ubyte.gz（训练图像，9.9MB）
train-labels-idx1-ubyte.gz（训练标签，29KB）
t10k-images-idx3-ubyte.gz（测试图像，1.6MB）
t10k-labels-idx1-ubyte.gz（测试标签，5KB）
💡 这些是 gzip 压缩的二进制文件，采用 IDX 文件格式（一种简单的数组存储格式）。

当你设置 download=True，PyTorch 会：

检查 ./data/MNIST/ 目录是否存在这些文件；
如果不存在，自动从上述 URL 下载；
解压并转换为内部可读格式（如 .pt 文件或直接加载）。
'''
train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
# 创建数据加载器（DataLoader）
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_set, batch_size=1000, shuffle=False)

# 2. 模型：最简单多层感知机（MLP, Multi-Layer Perceptron）
'''
关键设计细节
❓ 为什么输出层不用激活函数？
因为 PyTorch 的 nn.CrossEntropyLoss 内部会自动应用 LogSoftmax + NLLLoss
如果你手动加了 softmax，再用 CrossEntropyLoss，会导致双重 softmax，训练失败！
✅ 正确做法：

python
编辑
criterion = nn.CrossEntropyLoss()  # 输入：logits (B,10), labels (B,)
loss = criterion(outputs, labels)
❓ 为什么用 ReLU？
相比 Sigmoid/Tanh，ReLU：
计算简单（无指数运算）
缓解梯度消失问题
稀疏激活（约一半神经元输出为 0）
❓ 网络深度和宽度合理吗？
对 MNIST 来说，2 个隐藏层足够（数据简单）
512 → 256 是常见的“金字塔”结构（逐层减少神经元）
更深/更宽可能过拟合，更浅/更窄可能欠拟合
'''
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义网络层
        ‘’‘
        作用：将输入图像从 (B, 1, 28, 28) 展平为 (B, 784)
        为什么需要？
        全连接层（Linear）要求输入是一维向量，不能处理 2D/3D 结构。
        等价于 x.view(x.size(0), -1)
        ’‘’
        self.flat = nn.Flatten()
        ‘’‘
        第一个全连接层（Fully Connected / Dense）
        输入维度：28*28 = 784（一张展平的图像）
        输出维度：512（隐藏层神经元数量）
        自动创建权重矩阵 W: (784, 512) 和偏置 b: (512,)
        ’‘’
        self.fc1 = nn.Linear(28*28, 512)
        # 第二个隐藏层：512 → 256
        self.fc2 = nn.Linear(512, 256)
        '''
        输出层：256 → 10
        10 对应 MNIST 的 10 个类别（0~9）
        ⚠️ 注意：这里没有加 softmax！因为后续通常配合 CrossEntropyLoss 使用（它内部包含 log-softmax）
        '''
        self.fc3 = nn.Linear(256, 10)
        # 定义 ReLU 激活函数（可重复使用）
        # ReLU(x) = max(0, x)，引入非线性，使网络能拟合复杂函数
        self.relu = nn.ReLU()

    # 前向传播（forward 方法）,输入 x	(64, 1, 28, 28)	来自 DataLoader（已归一化）
    def forward(self, x):
        x = self.flat(x)    # 展平
        x = self.relu(self.fc1(x)) # 第一层特征提取
        x = self.relu(self.fc2(x)) # 第二层抽象
        return self.fc3(x)   # 每个样本对 10 个类别的“打分”（logits）
    
# 1. 选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 2. 创建模型并移至设备
model = MLP().to(device)
# 3. 损失函数 & 优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
'''
常见错误与注意事项
|错误|	原因|	解决方案|
| -- | -- | -- |
|CUDA out of memory|	GPU 显存不足|	减小 batch_size|
|模型在 CPU，数据在 GPU|	忘记 .to(device)|	确保 模型和数据都在同一设备|
|损失为 NaN|	学习率太大 / 数据未归一化|	检查 lr 和 Normalize|
|优化器不更新参数|	忘记 optimizer.zero_grad()|	每个 batch 开始前清零梯度|
'''


# 3. 训练循环（只跑 5 个 epoch，看准确率暴涨）
def train_one_epoch():
    model.train()
    total_loss = 0
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def test():
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
    acc = 100. * correct / len(test_loader.dataset)
    return acc

# 4. 开始训练
print("开始训练...")
for epoch in range(1, 6):  # 只跑 5 轮，几秒到一分钟就搞定
    loss = train_one_epoch()
    acc = test()
    print(f"Epoch {epoch:02d} | Loss: {loss:.4f} | Test Acc: {acc:.2f}%")

print("Step 1 完成！你已经让模型从随机猜（~10%）涨到 >97%")
