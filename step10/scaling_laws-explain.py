#!/usr/bin/env python3
# scaling_laws-explain.py — Chinchilla Scaling Law 实验（带详细中文注释）
# =======================================================================
# 本文件是 scaling_laws.py 的中文版教学注释。
# 核心代码完全相同，但每一行都有详细的中文解释。
#
# 学习目标：
#   1. 理解 Scaling Laws 的基本原理
#   2. 掌握 Chinchilla 论文的实验方法
#   3. 学会如何设计 compute-optimal 实验
#   4. 理解模型大小、数据量、算力之间的关系

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from model import ScalableVisionTransformer, compute_training_flops


# ============================================================
# 结果保存目录
# ============================================================
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"


# ============================================================
# 实验配置数据类
# ============================================================
@dataclass
class ExperimentConfig:
    """
    单个 Scaling 实验的配置。

    这个数据类封装了所有可调参数：
    - d_model: 模型隐藏层维度（越大模型越"宽"）
    - num_heads: 注意力头数
    - num_layers: Transformer 层数（越大模型越"深"）
    - d_ff: 前馈网络中间维度
    - num_train_samples: 训练数据量
    - epochs: 训练轮数
    """
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    patch_size: int = 7

    num_train_samples: int = 60000  # MNIST 完整训练集
    batch_size: int = 256

    epochs: int = 5
    lr: float = 1e-3
    warmup_epochs: int = 1

    name: str = "default"
    seed: int = 42

    total_flops: int = field(default=0, init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================
# 实验配置生成器
# ============================================================

def get_experiment_configs(args: argparse.Namespace) -> list[ExperimentConfig]:
    """
    根据预设配置生成实验组合。

    这里我们复制 Kaplan et al. (2020) 和 Hoffmann et al. (2022)
    的 Chinchilla 论文中的实验设计思路：

    【Kaplan 发现】
    随着模型参数数量和数据量的增加，损失函数遵循幂律衰减：
        L(N, D) = a * N^(-alpha) + b * D^(-beta) + L_inf
    其中 N 是参数量，D 是训练 token 数。

    【Chinchilla 的核心发现】
    对于固定的计算预算 C，存在最优的模型大小 N* 和数据量 D*：
        N* ∝ C^(1/2)
        D* ∝ C^(1/2)
    也就是说，模型大小和数据量应该以相同的比例增长。

    当前流行的做法是：
        如果计算量翻倍，应该同时增大模型大小和数据量。
        而不是只增大模型或者只增加数据。
    """
    configs: list[ExperimentConfig] = []

    if args.config == "minimal":
        # 最小配置：单点验证
        configs.append(ExperimentConfig(
            d_model=32, num_heads=2, num_layers=1,
            num_train_samples=1000, epochs=args.epochs,
            name="minimal",
        ))

    elif args.config == "default":
        # 默认配置：3 种模型大小 x 3 种数据比例
        # 这覆盖了从极小模型到中等模型的完整范围
        model_sizes = [
            # 极小模型：约 1K 参数
            {"d_model": 32, "num_heads": 2, "num_layers": 1, "d_ff": 128, "name": "tiny"},
            # 小模型：约 10K 参数
            {"d_model": 64, "num_heads": 4, "num_layers": 2, "d_ff": 256, "name": "small"},
            # 中等模型：约 50K 参数
            {"d_model": 128, "num_heads": 4, "num_layers": 4, "d_ff": 512, "name": "medium"},
        ]

        # 数据比例：10%, 50%, 100% 的 MNIST 训练集
        data_fractions = [0.1, 0.5, 1.0]

        for m_cfg in model_sizes:
            for frac in data_fractions:
                samples = int(60000 * frac)
                configs.append(ExperimentConfig(
                    d_model=m_cfg["d_model"],
                    num_heads=m_cfg["num_heads"],
                    num_layers=m_cfg["num_layers"],
                    d_ff=m_cfg["d_ff"],
                    num_train_samples=samples,
                    epochs=args.epochs,
                    name=f'{m_cfg["name"]}_data{frac:.1f}',
                ))

    elif args.config == "full":
        # 完整配置：5 种模型大小 x 5 种数据比例 = 25 个实验
        model_sizes = [
            {"d_model": 32, "num_heads": 2, "num_layers": 1, "d_ff": 128, "name": "xsmall"},
            {"d_model": 48, "num_heads": 3, "num_layers": 2, "d_ff": 192, "name": "small"},
            {"d_model": 96, "num_heads": 4, "num_layers": 4, "d_ff": 384, "name": "medium"},
            {"d_model": 128, "num_heads": 8, "num_layers": 6, "d_ff": 512, "name": "large"},
            {"d_model": 192, "num_heads": 8, "num_layers": 8, "d_ff": 768, "name": "xlarge"},
        ]

        data_fractions = [0.05, 0.1, 0.25, 0.5, 1.0]

        for m_cfg in model_sizes:
            for frac in data_fractions:
                samples = int(60000 * frac)
                configs.append(ExperimentConfig(
                    d_model=m_cfg["d_model"],
                    num_heads=m_cfg["num_heads"],
                    num_layers=m_cfg["num_layers"],
                    d_ff=m_cfg["d_ff"],
                    num_train_samples=samples,
                    epochs=args.epochs,
                    name=f'{m_cfg["name"]}_data{frac:.2f}',
                ))

    else:
        raise ValueError(f"未知配置: {args.config}")

    return configs


# ============================================================
# 数据加载
# ============================================================

def get_data_loaders(num_train_samples: int, batch_size: int = 256) -> tuple[DataLoader, DataLoader]:
    """
    加载 MNIST 数据集。

    关键步骤：
    1. 创建标准化变换（mean=0.1307, std=0.3081 是 MNIST 的统计值）
    2. 下载数据集（如果不存在）
    3. 按指定数量截取训练集子集
    4. 返回 DataLoader

    注意：在 Scaling Law 实验中，我们通过 num_train_samples 参数
    来控制数据量，从而模拟不同大小的训练集。
    """
    # 标准化变换：将像素值 [0,1] 映射到标准正态分布近似
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = torchvision.datasets.MNIST(
        './data', train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.MNIST(
        './data', train=False, download=True, transform=transform
    )

    # 如果需要少于全部数据，随机抽取子集
    if num_train_samples < len(train_set):
        # 使用固定种子确保可复现性
        indices = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(42))[
            :num_train_samples
        ].tolist()
        train_set = Subset(train_set, indices)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=1000, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    return train_loader, test_loader


# ============================================================
# 学习率调度器
# ============================================================

def get_lr_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    """
    线性 Warmup + Cosine Decay 学习率调度器。

    这是现代大模型训练的标准做法：
    1. 前 warmup_epochs 个 epoch 线性增加 LR
    2. 之后用余弦函数逐渐降低 LR

    好处：
    - Warmup 避免训练初期梯度爆炸
    - Cosine Decay 比固定 LR 更稳定，比 step decay 更平滑
    """
    warmup_steps = total_steps * (warmup_epochs / 5)
    decay_steps = total_steps - warmup_steps

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            # 线性 warmup
            return step / warmup_steps
        else:
            # 余弦衰减到最小值的 10%
            progress = (step - warmup_steps) / max(decay_steps, 1)
            return max(0.1, 0.5 * (1 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================
# 训练和评估
# ============================================================

def train_one_epoch(
    model: ScalableVisionTransformer,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """
    训练一个 epoch。

    关键操作：
    1. 前向传播 → 计算损失
    2. 反向传播 → 计算梯度
    3. 梯度裁剪 → 防止梯度爆炸（max_norm=1.0）
    4. 参数更新
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()       # 清零梯度
        output = model(data)        # 前向传播
        loss = criterion(output, target)  # 计算交叉熵损失
        loss.backward()             # 反向传播

        # 梯度裁剪：防止大梯度导致训练不稳定
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()            # 更新参数

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(
    model: ScalableVisionTransformer,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    在测试集上评估模型。

    返回：(平均损失, 准确率%)

    注意使用 @torch.no_grad() 装饰器可以节省显存，
    因为不需要保存中间激活值用于反向传播。
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        total_loss += criterion(output, target).item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

    avg_loss = total_loss / max(test_loader.__len__(), 1)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


# ============================================================
# 主实验运行器
# ============================================================

def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """
    运行单个 Scaling Law 实验。

    这个函数是实验的核心：
    1. 创建模型和数据
    2. 记录参数量和 FLOPs
    3. 训练并跟踪每个 epoch 的损失和准确率
    4. 返回所有指标

    返回值会被收集到 all_results 中，用于后续的分析和绘图。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)

    print(f"\n{'='*60}")
    print(f"实验: {cfg.name}")
    print(f"  d_model={cfg.d_model}, heads={cfg.num_heads}, layers={cfg.num_layers}")
    print(f"  训练样本={cfg.num_train_samples}, epochs={cfg.epochs}")
    print(f"  设备={device}")
    print(f"{'='*60}")

    # 准备数据
    train_loader, test_loader = get_data_loaders(cfg.num_train_samples, cfg.batch_size)

    # 创建模型
    model = ScalableVisionTransformer(
        patch_size=cfg.patch_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
    ).to(device)

    # 记录模型统计信息
    param_count = model.param_count()
    flops_per_sample = model.flops_per_sample()
    # 总训练 FLOPs = 单次前向 FLOPs × token数 × 6（前向+反向+优化器）
    cfg.total_flops = compute_training_flops(
        model, seq_len=model.seq_len,
        num_tokens=cfg.num_train_samples
    )

    print(f"  参数量: {param_count:,}")
    print(f"  单样本 FLOPs: {flops_per_sample:,}")
    print(f"  总训练 FLOPs: {cfg.total_flops:,}")

    # 训练设置
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    total_steps = (cfg.num_train_samples // cfg.batch_size) * cfg.epochs
    scheduler = get_lr_scheduler(optimizer, total_steps, cfg.warmup_epochs)

    # 训练循环
    best_acc = 0.0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 2),
        })

        print(f"  Epoch {epoch:3d}/{cfg.epochs}: train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc

    # 汇总结果
    results = {
        "name": cfg.name,
        "d_model": cfg.d_model,
        "num_heads": cfg.num_heads,
        "num_layers": cfg.num_layers,
        "d_ff": cfg.d_ff,
        "num_train_samples": cfg.num_train_samples,
        "param_count": param_count,
        "flops_per_sample": flops_per_sample,
        "total_flops": cfg.total_flops,
        "best_val_accuracy": round(best_acc, 2),
        "final_val_loss": history[-1]["val_loss"] if history else 0.0,
        "training_history": history,
    }

    print(f"\n  ✓ 最佳验证准确率: {best_acc:.2f}%")
    return results


# ============================================================
# 入口函数
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chinchilla Scaling Law 实验 — 在 MNIST 上复现"
    )
    parser.add_argument(
        "--config", type=str, default="default",
        choices=["minimal", "default", "full"],
        help="实验配置预设",
    )
    parser.add_argument("--epochs", type=int, default=5, help="每个实验的 epoch 数")
    parser.add_argument("--batch-size", type=int, default=256, help="批次大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    # 创建输出目录
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)

    # 获取实验配置
    configs = get_experiment_configs(args)
    print(f"正在运行 {len(configs)} 个实验配置...")

    # 运行所有实验
    all_results: list[dict[str, Any]] = []
    for i, cfg in enumerate(configs):
        print(f"\n[{i+1}/{len(configs)}] {cfg.name}")
        result = run_experiment(cfg)
        all_results.append(result)

    # 保存为 CSV（方便后续分析）
    csv_path = RESULTS_DIR / "scaling_laws.csv"
    fieldnames = ["name", "d_model", "num_heads", "num_layers", "d_ff",
                  "num_train_samples", "param_count", "flops_per_sample",
                  "total_flops", "best_val_accuracy", "final_val_loss"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in all_results:
            row = {k: result[k] for k in fieldnames}
            writer.writerow(row)

    print(f"\nCSV 结果已保存到: {csv_path}")

    # 保存为 JSON（保留完整训练历史）
    json_path = RESULTS_DIR / "scaling_laws.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"JSON 结果已保存到: {json_path}")

    # 打印汇总表
    print(f"\n{'='*80}")
    print(f"总 结")
    print(f"{'='*80}")
    print(f"{'名称':<20} {'参数量':>10} {'样本数':>10} {'总FLOPs':>15} {'准确率(%)':>8}")
    print(f"{'-'*80}")

    for r in all_results:
        print(f"{r['name']:<20} "
              f"{r['param_count']:>10,} "
              f"{r['num_train_samples']:>10,} "
              f"{r['total_flops']:>15,} "
              f"{r['best_val_accuracy']:>8.2f}")

    print(f"{'='*80}")

    # 生成图表
    try:
        generate_plots(all_results)
    except ImportError:
        print("\n提示: matplotlib 未安装，跳过绘图。")
    except Exception as e:
        print(f"\n提示: 绘图失败: {e}")

    print("\n完成！")


def generate_plots(results: list[dict[str, Any]]) -> None:
    """
    生成 Scaling Law 图表。

    四张图分别展示：
    1. 准确率 vs 参数量（按数据量着色）
    2. 准确率 vs 数据量（按模型大小着色）
    3. 准确率 vs 总算力
    4. Chinchilla 空间：参数量 vs 数据量
    """
    import matplotlib
    matplotlib.use("Agg")  # 非交互后端
    import matplotlib.pyplot as plt
    import numpy as np

    params = np.array([r["param_count"] for r in results])
    tokens = np.array([r["num_train_samples"] for r in results])
    flops = np.array([r["total_flops"] for r in results])
    accuracies = np.array([r["best_val_accuracy"] for r in results])

    names = [r["name"] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 图1a: 准确率 vs 参数量
    ax = axes[0, 0]
    data_fractions = sorted(set(
        r["num_train_samples"] / 60000 for r in results
    ))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(data_fractions)))

    for frac, color in zip(data_fractions, colors):
        subset = [(p, a) for r, p, a, f in zip(results, params, accuracies, tokens)
                  if abs(f / 60000 - frac) < 0.01]
        if subset:
            subset.sort(key=lambda x: x[0])
            ps, accs = zip(*subset)
            ax.plot(ps, accs, "o-", label=f"数据={frac:.0%}", color=color, markersize=4)

    ax.set_xscale("log")
    ax.set_xlabel("参数量")
    ax.set_ylabel("验证准确率 (%)")
    ax.set_title("准确率 vs 模型大小（按数据量分组）")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 图1b: 准确率 vs 数据量
    ax = axes[0, 1]
    model_sizes = sorted(set(
        (r["d_model"], r["num_layers"]) for r in results
    ))
    for (dm, nl), color in zip(model_sizes, colors):
        subset = [(t, a) for r, t, a in zip(results, tokens, accuracies)
                  if r["d_model"] == dm and r["num_layers"] == nl]
        if subset:
            subset.sort(key=lambda x: x[0])
            ts, accs = zip(*subset)
            ax.plot(ts, accs, "o-", label=f"d={dm},L={nl}", color=color, markersize=4)

    ax.set_xscale("log")
    ax.set_xlabel("训练样本数")
    ax.set_ylabel("验证准确率 (%)")
    ax.set_title("准确率 vs 数据量（按模型分组）")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 图1c: 准确率 vs 总算力
    ax = axes[1, 0]
    scatter = ax.scatter(flops, accuracies, c=params, cmap="viridis", s=30, alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("总训练 FLOPs")
    ax.set_ylabel("验证准确率 (%)")
    ax.set_title("准确率 vs 算力（颜色=参数量）")
    plt.colorbar(scatter, ax=ax, label="参数量")
    ax.grid(True, alpha=0.3)

    # 图1d: Chinchilla 空间
    ax = axes[1, 1]
    valid = accuracies > 0
    if valid.sum() >= 3:
        log_params = np.log10(params[valid])
        log_tokens = np.log10(tokens[valid])
        log_acc = np.log10(accuracies[valid] + 1)

        coeffs = np.polyfit(
            np.column_stack([log_params, log_tokens]),
            log_acc, 1
        )
        ax.text(0.05, 0.95,
                f"幂律拟合 (log-log):\nacc ~ params^{coeffs[0]:.2f} "
                f"× data^{coeffs[1]:.2f}",
                transform=ax.transAxes, fontsize=8,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    ax.scatter(params, tokens, c=accuracies, cmap="viridis", s=30, alpha=0.7, edgecolors="gray")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("参数量")
    ax.set_ylabel("训练样本数")
    ax.set_title("Chinchilla 空间：参数量 vs 数据量")
    plt.colorbar(plt.cm.ScalarMappable(cmap="viridis"), ax=ax, label="准确率 (%)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "scaling_laws.png", dpi=150, bbox_inches="tight")
    print(f"图表已保存到: {PLOTS_DIR / 'scaling_laws.png'}")
    plt.close()


if __name__ == "__main__":
    main()
