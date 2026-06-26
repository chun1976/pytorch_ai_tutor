# 训练 Vision Transformer 的完整流程（教学注释版）
# ================================================
# 用法：
#   python train_transformer.py [--epochs 15] [--lr 1e-3] [--batch-size 256]
from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from model import VisionTransformer
from utils import Trainer, get_device


# ============================================================
# 1. 图像预处理
# ============================================================
'''
1. 数据预处理 Pipeline
   与 step01 相同，使用 ToTensor + Normalize。
   对于 ViT 模型，我们通常不需要数据增强（因为 Transformer 本身有很强的正则化能力）。
   但如果数据集较小，可以考虑添加 RandomResizedCrop 和 RandomHorizontalFlip。
'''
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# ============================================================
# 2. 数据加载
# ============================================================
'''
2. DataLoader 参数选择
   - batch_size=256：ViT 比 MLP 需要更大的 batch，因为训练更不稳定
   - num_workers=4：更多的工作进程可以加速数据加载
   - pin_memory=True：如果使用 GPU，锁页内存可以加速数据传输
'''
train_set = torchvision.datasets.MNIST(
    './data', train=True, download=True, transform=transform
)
test_set = torchvision.datasets.MNIST(
    './data', train=False, download=True, transform=transform
)

train_loader: DataLoader = DataLoader(
    train_set, batch_size=256, shuffle=True,
    num_workers=4, pin_memory=True,
)
test_loader: DataLoader = DataLoader(
    test_set, batch_size=1000, shuffle=False,
    num_workers=4, pin_memory=True,
)


# ============================================================
# 3. 模型与训练
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT on MNIST")
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=256)
    args: Any = parser.parse_args()

    # Override batch_size from args
    train_loader.batch_size = args.batch_size
    test_loader.batch_size = 1000

    '''
    3. ViT 模型配置
       patch_size=7：MNIST 是 28x28，分成 4x4=16 个 patches
       d_model=384：隐藏维度，比原始 ViT（768）小，因为 MNIST 很简单
       num_heads=8：注意力头数，384/8=48 维/头
       num_layers=6：6 层 Transformer，比原始 ViT（12 层）浅
       
       这些参数是针对 MNIST 优化的：
       - ImageNet 上的 ViT-Base：patch_size=16, d_model=768, num_heads=12, num_layers=12
       - MNIST 上的 ViT：patch_size=7, d_model=384, num_heads=8, num_layers=6
    '''
    model = VisionTransformer(
        patch_size=7, d_model=384, num_heads=8, num_layers=6
    )

    # 训练器自动处理训练循环、checkpoint、TensorBoard
    trainer = Trainer(model, train_loader, test_loader, args)
    trainer.run()


if __name__ == "__main__":
    main()
