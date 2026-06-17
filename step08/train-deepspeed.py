#!/usr/bin/env python3
"""
Step 08 - DeepSpeed ZeRO 训练
===============================
使用 DeepSpeed 框架进行 ZeRO 训练。
- ZeRO-2: 分片优化器状态 + 梯度
- ZeRO-3: 分片优化器状态 + 梯度 + 参数

用法（需要安装 deepspeed: pip install deepspeed）：
    deepspeed train-deepspeed.py --epochs 10 --batch-size 256

注意：此脚本使用 LargeViT 模型。如需使用 LLaMA 模型，
请修改第 21 行的导入语句：
    from model_llama import LLaMA, LLaMAConfig, llama_config_1b
    model = LLaMA(llama_config_1b())
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import json
from pathlib import Path

from model import LargeViT


def get_deepspeed_config(zero_stage=2):
    """生成 DeepSpeed 配置。"""
    config = {
        "train_micro_batch_size_per_gpu": 256,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 1e-4
            }
        },
        "amp": {
            "enabled": True,
            "opt_level": "O2"
        },
        "zero_optimization": {
            "stage": zero_stage,
            "offload_optimizer": {
                "device": "cpu" if zero_stage >= 3 else "none",
                "pin_memory": True
            }
        },
        "steps_per_print": 100,
        "gradient_accumulation_steps": 1,
        "gradient_clipping": 1.0,
    }
    return config


def train_one_epoch_ds(model, train_loader, criterion, optimizer, device):
    """DeepSpeed 训练一个 epoch。"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        output = model(data)
        loss = criterion(output, target)

        model.backward(loss)
        model.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += len(data)

    return total_loss / len(train_loader), correct / total


def test_epoch_ds(model, test_loader, criterion, device):
    """测试。"""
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
    parser = argparse.ArgumentParser(description="DeepSpeed ZeRO 训练")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--zero-stage", type=int, default=2, choices=[2, 3],
                        help="ZeRO 阶段: 2=优化器+梯度分片, 3=参数+优化器+梯度分片")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    # 检查 DeepSpeed 是否安装
    try:
        import deepspeed
    except ImportError:
        print("DeepSpeed 未安装。运行: pip install deepspeed")
        print("或者直接运行: deepspeed train-deepspeed.py")
        return

    # 生成配置
    config = get_deepspeed_config(zero_stage=args.zero_stage)
    print(f"DeepSpeed ZeRO stage: {args.zero_stage}")
    print(f"Config: {json.dumps(config, indent=2)}")

    # 数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_set = torchvision.datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    test_loader = DataLoader(
        test_set, batch_size=1000, shuffle=False, num_workers=4
    )

    # 模型
    model = LargeViT()
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    # DeepSpeed 初始化
    model, optimizer, _, _ = deepspeed.initialize(
        config=config,
        model=model,
        model_parameters=model.parameters(),
    )

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch_ds(
            model, train_loader, nn.CrossEntropyLoss(), optimizer, "cuda"
        )
        test_loss, test_acc = test_epoch_ds(
            model, test_loader, nn.CrossEntropyLoss(), "cuda"
        )

        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc*100:.1f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            Path("checkpoints").mkdir(exist_ok=True)
            model.save_checkpoint("checkpoints", "ds_best")

    print(f"\n最佳测试准确率: {best_acc*100:.2f}%")


if __name__ == "__main__":
    main()
