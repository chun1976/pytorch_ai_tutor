# 训练 Vision Transformer 的完整流程
# ====================================
# 用法：
#   python train_transformer.py [--epochs 15] [--lr 1e-3] [--batch-size 256]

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

train_loader = DataLoader(
    train_set, batch_size=256, shuffle=True,
    num_workers=4, pin_memory=True
)
test_loader = DataLoader(
    test_set, batch_size=1000, shuffle=False,
    num_workers=4, pin_memory=True
)

# ============================================================
# 3. 模型与训练
# ============================================================
model = VisionTransformer(patch_size=7, d_model=384, num_heads=8, num_layers=6)

# 训练器自动处理训练循环、checkpoint、TensorBoard
trainer = Trainer(model, train_loader, test_loader)
trainer.run()
