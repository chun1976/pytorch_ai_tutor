# train.py
import argparse
from utils import Trainer, get_device
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        '''
        1. 为什么用 nn.Sequential？
            nn.Sequential 是 PyTorch 中用于按顺序堆叠层的容器。
            优点：
            代码简洁、可读性强；
            自动处理前向传播（无需手动写 x = layer(x) 多次）；
            适合线性流水线结构（如 MLP）。
        '''
        self.net = nn.Sequential(
            '''
            nn.Flatten() 的作用
            MNIST 图像是 28×28 的灰度图，输入张量形状通常是 [B, 1, 28, 28]（B = batch size）。
                Flatten() 将其展平为 [B, 784]，因为全连接层（Linear）只能接受一维特征向量。
                等价于 x.view(x.size(0), -1)，但更清晰、安全。
            '''
            nn.Flatten(),
            '''
                全连接层（Linear）的设计逻辑
                第一层：Linear(784, 512)
                输入：784 维（28×28 像素）
                输出：512 维 → 降维 + 特征提取
                这是“宽进”策略：先扩展表示能力，再逐步压缩。
            '''
            nn.Linear(28*28, 512), nn.ReLU(),
            '''
            第二层：Linear(512, 256)
            进一步抽象特征，减少参数量，防止过拟合。
            保持非线性表达能力。
            '''
            nn.Linear(512, 256), nn.ReLU(),
            '''
            输出层：Linear(256, 10)
            10 个输出对应 MNIST 的 10 个类别（数字 0~9）。
            注意：这里没有加 Softmax！
            ✅ 为什么不用 Softmax？
            因为 PyTorch 的 CrossEntropyLoss 内部会自动对 logits 做 softmax + 负对数似然。如果提前加 softmax，反而会导致数值不稳定或训练失效。
            '''
            nn.Linear(256, 10)
        )

    '''
    是 PyTorch 中自定义神经网络模块（nn.Module 子类）必须实现的核心方法。它定义了数据如何流经模型，即“前向传播”（forward pass）的逻辑。
    forward 方法的本质
        在 PyTorch 中：
        所有模型都继承自 torch.nn.Module。
        当你调用 model(input) 时，PyTorch 自动调用 model.forward(input)。
        因此，forward 定义了 输入 → 输出 的计算过程。
        ✅ 没有 forward，模型就无法工作！
    self.net 是一个 nn.Sequential 容器，内部已经按顺序定义好了所有层。
f   orward 的作用就是：把输入 x 依次传给 self.net 中的每一层。
    '''
    def forward(self, x): return self.net(x)

def main():
    parser = argparse.ArgumentParser()
    '''
    参数说明：
    --batch-size：每批处理多少张图像（默认 128）。
    --epochs：训练多少轮（默认 10 轮）。
    --lr：学习率（默认 0.001，即 Adam 优化器常用值）。
    '''
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),                      # 把 PIL/numpy → [0,1] 的 tensor
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST 官方均值和标准差
    ])
    # 加载数据集（这里用了 torchvision 的快捷方式，真实项目里你会自己写 Dataset）
    train_set = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
    # 创建 DataLoader（这四行参数几乎出现在所有工业代码里）
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=4, pin_memory=True)
    # 定义模型（Step2 用的是最简单的三层 MLP）
    model = MLP()
    # 创建我们 Step2 写好的工业级 Trainer（核心！）
    trainer = Trainer(model, train_loader, test_loader, args)
    # 记录历史最佳准确率，用来保存 best.pt
    best_acc = 0
    # 主训练循环（支持断点续训！）
    for epoch in range(trainer.start_epoch, args.epochs + 1):
        # 训练一个 epoch
        trainer.train_one_epoch(epoch)
        # 测试并得到当前准确率
        acc = trainer.test(epoch)
        # 每轮都保存 latest.pt（断点续训关键）
        trainer.save_checkpoint(epoch)
        # 如果当前是历史最好，就额外保存 best.pt
        if acc > best_acc:
            best_acc = acc
            trainer.save_checkpoint(epoch, is_best=True)

    print(f"Training finished! Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    main()
