# train_step5.py（教学注释版）
# Step 5: FlashAttention + RoPE 训练脚本
from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from model_step5 import VisionTransformerStep5
from utils import Trainer, get_device
import matplotlib.pyplot as plt


def get_mnist_loaders(batch_size: int = 256) -> tuple[DataLoader, DataLoader]:
    '''
    1. 数据加载器
       与 step03 类似，但根据 CUDA 可用性动态调整 num_workers 和 pin_memory。
       CPU 模式下 num_workers=0 避免不必要的进程开销。
    '''
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST('./data', train=False, transform=transform)

    num_workers = 2 if torch.cuda.is_available() else 0
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set, batch_size=1000, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    return train_loader, test_loader


def visualize_attention(
    model: torch.nn.Module,
    test_loader: DataLoader,
    use_rope: bool = False,
    save_path: str = "attention_step5.png",
) -> None:
    '''
    2. 注意力可视化
       训练完成后，可视化最后一层的注意力权重。
       这可以帮助我们理解模型关注图像的哪些区域。
       
       鲁棒处理：
       - 如果使用了 FlashAttention，attn_weights 为 None
       - 自动处理不同维度的注意力权重 (B,H,N,N) / (B,N,N) / (N,N)
       - 平均多头输出，得到单个注意力图
    '''
    model.eval()
    device = get_device()
    data, _ = next(iter(test_loader))
    data = data[:9].to(device)

    with torch.no_grad():
        _, attn_weights = model(data, return_attn=True)

    if attn_weights is None:
        print("FlashAttention 不返回权重，跳过可视化")
        return

    # 鲁棒处理不同维度的注意力权重
    if attn_weights.dim() == 4:  # (B, H, N, N)
        attn = attn_weights[0].mean(0).cpu().numpy()  # 平均头 (N, N)
    elif attn_weights.dim() == 3:  # (B, N, N)
        attn = attn_weights[0].cpu().numpy()
    elif attn_weights.dim() == 2:  # (N, N)
        attn = attn_weights.cpu().numpy()
    else:
        print("权重维度异常，跳过")
        return

    plt.figure(figsize=(6, 5))
    im = plt.imshow(attn, cmap='viridis')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f"Attention Map\n{'RoPE' if use_rope else 'Standard Pos'}", fontsize=14)
    plt.xlabel("Key Patches")
    plt.ylabel("Query Patches")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    print(f"热力图保存: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: FlashAttention + RoPE")
    parser.add_argument('--rope', action='store_true', default=False)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--lr', type=float, default=1e-3)
    args: Any = parser.parse_args()

    print("=" * 60)
    print(f"Step 5 配置: RoPE={'开启' if args.rope else '关闭'} | Epochs={args.epochs}")
    print("=" * 60)

    train_loader, test_loader = get_mnist_loaders()

    '''
    3. 模型初始化
       use_rope=True/False 控制是否使用旋转位置编码。
       可以尝试两种配置并对比效果。
    '''
    model = VisionTransformerStep5(use_rope=args.rope).to(get_device())

    trainer_args = argparse.Namespace(lr=args.lr, epochs=args.epochs, batch_size=256)
    trainer = Trainer(model, train_loader, test_loader, trainer_args)
    trainer.best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        trainer.train_one_epoch(epoch)
        acc = trainer.test(epoch)
        trainer.save_checkpoint(epoch)
        if acc > trainer.best_acc:
            trainer.best_acc = acc
            trainer.save_checkpoint(epoch, is_best=True)
        print(f"Epoch {epoch:02d} | Test Acc: {acc:.2f}% | Best: {trainer.best_acc:.2f}%")

        if epoch == args.epochs:
            visualize_attention(model, test_loader, use_rope=args.rope)

    print("Step 5 完成！")


if __name__ == "__main__":
    main()
