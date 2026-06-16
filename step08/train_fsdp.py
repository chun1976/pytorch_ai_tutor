#!/usr/bin/env python3
"""
Step 08 - FSDP 分片训练
========================
使用 torch.distributed.fsdp.FullyShardedDataParallel 实现模型参数分片。
适合显存不足以容纳完整模型的场景。

用法：
    torchrun --standalone --nproc_per_node=2 train_fsdp.py [--epochs EPOCHS]

注意：FSDP 需要多进程启动（torchrun），不能用 python 直接运行。
"""
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
import argparse
import math


class LargeViT(nn.Module):
    """稍大的 ViT 用于 FSDP 演示。"""
    def __init__(self, patch_size=7, d_model=512, num_heads=8, num_layers=12, dropout=0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
                dropout=dropout, batch_first=True
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.mlp_head = nn.Linear(d_model, 10)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        x = x.mean(dim=1)
        return self.mlp_head(x)


def setup(rank, world_size):
    """初始化分布式环境。"""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    """清理分布式环境。"""
    dist.destroy_process_group()


def train_one_epoch_fsdp(model, train_loader, criterion, optimizer, rank, device):
    """FSDP 训练一个 epoch。"""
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

    return total_loss / len(train_loader), correct / total


def test_epoch_fsdp(model, test_loader, criterion, rank, device):
    """FSDP 测试。"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += len(data)

    return total_loss / len(test_loader), correct / total


def main():
    parser = argparse.ArgumentParser(description="FSDP 训练")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    # 获取进程信息
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")

    if rank == 0:
        print(f"FSDP: world_size={world_size}, device={device}")

    # 数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_set = torchvision.datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST("./data", train=False, download=True, transform=transform)

    # FSDP 需要 DistributedSampler
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=train_sampler, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=2)

    # 模型
    model = LargeViT().to(device)

    # 用 FSDP 包装模型
    auto_wrap_policy = size_based_auto_wrap_policy(min_num_params=1000)
    mixed_precision_policy = MixedPrecision(
        param_dtype=torch.float16,
        reduce_dtype=torch.float16,
        buffer_dtype=torch.float32,
    )

    model = FSDP(
        model,
        mixed_precision=mixed_precision_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=auto_wrap_policy,
        device_id=device,
    )

    if rank == 0:
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {param_count:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if rank == 0:
        print(f"\n开始 FSDP 训练 {args.epochs} epochs...\n")

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        train_loss, train_acc = train_one_epoch_fsdp(
            model, train_loader, criterion, optimizer, rank, device
        )
        test_loss, test_acc = test_epoch_fsdp(
            model, test_loader, criterion, rank, device
        )

        if rank == 0:
            print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
                  f"Test Loss: {test_loss:.4f} Acc: {test_acc*100:.1f}%")

            if test_acc > best_acc:
                best_acc = test_acc
                # FSDP 保存需要 unwrap
                from torch.distributed.fsdp import FullStateDictConfig, FullStateDictState
                from torch.distributed.fsdp import StateDictType

                with FSDP.state_dict_type(
                    model,
                    StateDictType.FULL_STATE_DICT,
                    FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                ):
                    checkpoint = model.state_dict()
                    Path("checkpoints").mkdir(exist_ok=True)
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": checkpoint,
                        "test_acc": best_acc,
                    }, "checkpoints/best_fsdp.pth")

    if rank == 0:
        print(f"\n最佳测试准确率: {best_acc*100:.2f}%")

    cleanup()


if __name__ == "__main__":
    from pathlib import Path
    main()
