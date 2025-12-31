# train_transformer.py
# PyTorch 核心库，用于张量计算和自动微分。
import torch
# 神经网络模块（如 Linear, LayerNorm, Module 等），用于构建模型。
import torch.nn as nn
# PyTorch 的计算机视觉库，包含常用数据集（如 MNIST）、模型和图像变换工具。
import torchvision
# 图像预处理工具，用于对输入图像做标准化、转张量等操作。
import torchvision.transforms as transforms
# 用于高效地加载数据（支持批处理、多进程、打乱顺序等）。
from torch.utils.data import DataLoader
# 从本地 model.py 文件导入自定义的 VisionTransformer 类（即 ViT 模型实现）。
from model import VisionTransformer
'''
从 utils.py 导入两个工具：
Trainer：一个封装了训练/测试逻辑的类（可能是你在 Step 2 中写的）。
get_device：用于自动选择 GPU（如果可用）或 CPU。
'''
from utils import Trainer, get_device  # 直接复用你 Step 2 的 Trainer！
'''
定义图像预处理流程：
    ToTensor()：将 PIL 图像（0–255 的 uint8）转换为 [0,1] 范围的 FloatTensor，并把通道维度移到最前（HWC → CHW）。
    Normalize(mean, std)：对张量进行标准化：(x - mean) / std。
    这里的 (0.1307,) 和 (0.3081,) 是 MNIST 训练集的 全局均值和标准差（单通道灰度图，所以是单元素元组）。
'''
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
'''
加载 MNIST 训练集：
    数据存储在 ./data 目录。
    train=True 表示加载 60,000 张训练图像。
    download=True：如果本地没有数据，自动下载。
    应用上面定义的 transform 预处理。
'''
train_set = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
# 加载 MNIST 测试集（10,000 张图像），其他参数同上。

test_set  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
'''
创建训练数据加载器：
batch_size=256：每批 256 张图像。
shuffle=True：每个 epoch 打乱数据顺序，防止过拟合。
num_workers=4：使用 4 个子进程并行加载数据（加速 I/O）。
pin_memory=True：将数据加载到 CUDA 固定内存中，加速 GPU 传输（当使用 GPU 时有效）。
'''
train_loader = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
'''
创建测试数据加载器：
batch_size=1000：测试时通常用更大 batch（因无需梯度计算）。
shuffle=False：测试不需要打乱顺序。
'''
test_loader  = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=4, pin_memory=True)
'''
实例化 Vision Transformer 模型：
patch_size=7：MNIST 图像是 28×28，28 ÷ 7 = 4，所以每张图被划分为 4×4=16 个 patch。
d_model=384：Transformer 的隐藏层维度（即 token embedding 维度）。
num_heads=8：多头注意力机制的头数。
num_layers=6：Transformer 编码器堆叠层数。
✅ 注意：ViT 通常用于大图像（如 224×224），但在小数据集（如 MNIST）上也可以简化使用。
'''
model = VisionTransformer(patch_size=7, d_model=384, num_heads=8, num_layers=6)
# trainer = Trainer(model, train_loader, test_loader, args=None)  # 直接用你 Step 2 的 Trainer 类

# 直接跑！
import argparse
#parser = argparse.Namespace(lr=3e-4, epochs=15, batch_size=256)
#trainer.args = args

args = argparse.Namespace()
# 学习率 lr = 0.001（比常见的 3e-4 更大，可能适合小模型/小数据集）
args.lr = 1e-3
# 训练轮数 epochs = 15
args.epochs = 15
# 批大小 batch_size = 256（与 DataLoader 一致）
args.batch_size=256
'''
实例化 Trainer 类，传入：
模型
训练/测试数据加载器
超参数 args
'''
trainer = Trainer(model,train_loader,test_loader,args)
# 初始化最佳准确率（用于保存最佳模型）。虽然 Trainer 可能已有该属性，但这里显式重置为 0，确保从头开始记录。
trainer.best_acc = 0

for epoch in range(1, 16):
    #调用 Trainer 的训练方法，训练一个完整 epoch。
    #内部应包含：前向传播、损失计算、反向传播、优化器更新。
    trainer.train_one_epoch(epoch)
    # 在当前 epoch 结束后，在测试集上评估模型，返回准确率 acc。
    acc = trainer.test(epoch)
    trainer.save_checkpoint(epoch)
    '''
    如果当前准确率超过历史最佳：
        更新 best_acc
        保存为“最佳模型”（通常命名为 best.pth 或类似）
        ✅ getattr(trainer, 'best_acc', 0) 是安全获取属性的方式，若 best_acc 不存在则默认为 0。
    '''
    # 如果当前准确率超过历史最佳：
    if acc > getattr(trainer, 'best_acc', 0):
        trainer.best_acc = acc
        trainer.save_checkpoint(epoch, is_best=True)
