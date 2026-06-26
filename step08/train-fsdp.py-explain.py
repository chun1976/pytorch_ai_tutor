#!/usr/bin/env python3
"""
Step 08 - FSDP 分片训练（教学注释版）
======================================
使用 torch.distributed.fsdp.FullyShardedDataParallel 实现模型参数分片。
适合显存不足以容纳完整模型的场景。

用法：
    torchrun --standalone --nproc_per_node=2 train-fsdp.py [--epochs EPOCHS]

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
from pathlib import Path

from model import LargeViT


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

    '''
    1. DistributedSampler for FSDP
       FSDP 也需要 DistributedSampler 来分配数据。
       与 DDP 相同，每个 rank 只处理自己的数据子集。
    '''
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=train_sampler, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=2)

    # 模型
    model = LargeViT().to(device)
    if rank == 0:
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {param_count:,}")

    '''
    2. FSDP 包装策略
       FSDP 的核心思想：将模型参数分片到多个 GPU 上。
       
       与 DDP 的区别：
       - DDP：每个 GPU 持有完整的模型副本
       - FSDP：每个 GPU 只持有部分参数分片
       
       例如：10 亿参数的模型，4 个 GPU
       - DDP：每个 GPU 需要 4GB 显存存参数（共 16GB）
       - FSDP：每个 GPU 只需要 1GB 显存存参数（共 4GB）
       
       auto_wrap_policy：
       - size_based_auto_wrap_policy(min_num_params=1000)
       - 自动将参数量 > 1000 的子模块包装成独立的 FSDP 单元
       - 这有助于细粒度的参数分片
       
       mixed_precision_policy：
       - param_dtype=torch.float16：参数存储为 FP16
       - reduce_dtype=torch.float16：梯度归一化为 FP16
       - buffer_dtype=torch.float32：缓冲区保持 FP32（如 BatchNorm 统计量）
       
       这种混合精度策略进一步减少了显存占用。
    '''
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
                '''
                3. FSDP 的 checkpoint 保存
                   FSDP 包装后的模型不能直接调用 state_dict()，
                   因为参数是分片的。需要使用 state_dict_type 来：
                   - 临时将所有分片合并为完整状态字典
                   - 卸载到 CPU（节省 GPU 显存）
                   - 仅在 rank 0 保存（其他进程不需要）
                '''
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
    from torch.distributed.fsdp import FullStateDictConfig, FullStateDictState
    from torch.distributed.fsdp import StateDictType
    main()
