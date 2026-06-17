# 训练 Vision Transformer 的完整流程
# ====================================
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
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# ============================================================
# 2. 数据加载
# ============================================================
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

    model = VisionTransformer(
        patch_size=7, d_model=384, num_heads=8, num_layers=6
    )

    # 训练器自动处理训练循环、checkpoint、TensorBoard
    trainer = Trainer(model, train_loader, test_loader, args)
    trainer.run()


if __name__ == "__main__":
    main()
