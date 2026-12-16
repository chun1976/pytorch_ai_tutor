#!/usr/bin/env python3
"""
Step 07：分布式数据并行训练（DDP）
=====================================
使用 torch.distributed 实现单机多卡训练。
- init_process_group: 初始化进程组（NCCL backend）
- DistributedSampler: 多卡数据采样
- DistributedDataParallel: 多卡模型包装
- rank 控制：仅 rank 0 打印日志和保存 checkpoint

用法：
    torchrun --standalone --nproc_per_node=2 train_ddp.py [--epochs 10]
    torchrun --standalone --nproc_per_node=4 train_ddp.py [--epochs 10]

注意：DDP 必须用 torchrun 启动，不能用 python 直接运行。
"""
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import argparse


class MultiHeadAttention(nn.Module):
    """标准多头注意力。"""
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size = x.size(0)
        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(attn_output), attn_weights


class TransformerBlock(nn.Module):
    """Transformer 编码器块。"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, attn_weights = self.attn(x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, attn_weights


class VisionTransformer(nn.Module):
    """Vision Transformer，用于 DDP 训练演示。"""
    def __init__(self, patch_size=7, d_model=384, num_heads=8, num_layers=6, num_classes=10, dropout=0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model))

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)                   # (B, d, 4, 4)
        x = x.flatten(2).transpose(1, 2)          # (B, 16, d)
        x = x + self.pos_embed

        for block in self.blocks:
            x, _ = block(x)

        x = self.norm(x.mean(dim=1))
        return self.head(x)


def setup(rank, world_size):
    """初始化分布式环境；无 GPU 时回退到 gloo/CPU。"""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    if use_cuda:
        torch.cuda.set_device(rank)


def cleanup():
    """清理分布式环境。"""
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="DDP 分布式训练")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    # 获取当前进程 rank 和总进程数
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))

    setup(rank, world_size)
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{rank}" if use_cuda else "cpu")

    if rank == 0:
        print(f"DDP: world_size={world_size}, rank={rank}, device={device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 数据：训练集使用 DistributedSampler
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # rank 0 downloads first; concurrent downloads corrupt the archive
    if rank == 0:
        torchvision.datasets.MNIST("./data", train=True, download=True, transform=train_transform)
        torchvision.datasets.MNIST("./data", train=False, download=True, transform=train_transform)
    dist.barrier()
    train_set = torchvision.datasets.MNIST("./data", train=True, download=False, transform=train_transform)
    test_set = torchvision.datasets.MNIST("./data", train=False, download=False, transform=train_transform)

    # DistributedSampler 确保不同 rank 拿到不同的数据子集
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=1000,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # 模型
    model = VisionTransformer(d_model=256, num_heads=4, num_layers=4).to(device)
    if rank == 0:
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {param_count:,}")

    # 用 DDP 包装模型
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[rank] if use_cuda else None,
        output_device=rank if use_cuda else None,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if rank == 0:
        print(f"\n开始 DDP 训练 {args.epochs} epochs...\n")

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        # 每个 epoch 设置不同的 shuffle seed
        train_sampler.set_epoch(epoch)

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += len(data)

        train_acc = correct / total
        avg_loss = total_loss / len(train_loader)

        # rank 0 打印日志
        if rank == 0:
            # 测试
            model.eval()
            test_correct = 0
            test_total = 0
            test_loss = 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    test_loss += criterion(output, target).item()
                    pred = output.argmax(dim=1)
                    test_correct += pred.eq(target).sum().item()
                    test_total += len(data)

            test_acc = test_correct / test_total
            print(f"Epoch {epoch:2d} | Train Loss: {avg_loss:.4f} Acc: {train_acc*100:.1f}% | "
                  f"Test Loss: {test_loss/len(test_loader):.4f} Acc: {test_acc*100:.1f}%")

            if test_acc > best_acc:
                best_acc = test_acc
                os.makedirs("checkpoints", exist_ok=True)
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.module.state_dict(),  # .module 解包 DDP
                    "test_acc": best_acc,
                }, "checkpoints/best_ddp.pth")

    if rank == 0:
        print(f"\n最佳测试准确率: {best_acc*100:.2f}%")

    cleanup()


if __name__ == "__main__":
    main()
