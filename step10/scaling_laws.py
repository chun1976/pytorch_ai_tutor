#!/usr/bin/env python3
# scaling_laws.py — Chinchilla Scaling Law Experiment Runner
# ==========================================================
# Reproduce the Chinchilla/Kaplan scaling law experiments on MNIST.
#
# Key experiments:
#   1. Vary model size (d_model, num_layers) while keeping data fixed
#   2. Vary data size while keeping model fixed
#   3. Find compute-optimal configurations (Kaplan et al. power law)
#
# Usage:
#   python scaling_laws.py [--config default] [--epochs 5]
#
# Configs:
#   default  — small sweep (fast, for verification)
#   full     — full Chinchilla-style sweep (slower)
#   minimal  — one-point sanity check
#
# Output:
#   - results/ directory with CSV and JSON experiment logs
#   - Plots saved to results/plots/
#   - Console summary table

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
# 1. Configuration
# ============================================================
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"


@dataclass
class ExperimentConfig:
    """Configuration for a single scaling experiment."""
    # Model config
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    patch_size: int = 7

    # Data config
    num_train_samples: int = 60000  # full MNIST training set
    batch_size: int = 256

    # Training config
    epochs: int = 5
    lr: float = 1e-3
    warmup_epochs: int = 1

    # Metadata
    name: str = "default"
    seed: int = 42

    # Computed
    total_flops: int = field(default=0, init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================
# 2. Experiment Configurations
# ============================================================

def get_experiment_configs(args: argparse.Namespace) -> list[ExperimentConfig]:
    """
    Define experiment sweeps based on the chosen config preset.

    This is where we replicate the Chinchilla methodology:
    - Vary model size across orders of magnitude
    - Vary dataset size across orders of magnitude
    - Hold compute roughly constant for some configurations
    """
    configs: list[ExperimentConfig] = []

    if args.config == "minimal":
        # Single point: sanity check
        configs.append(ExperimentConfig(
            d_model=32, num_heads=2, num_layers=1,
            num_train_samples=1000, epochs=args.epochs,
            name="minimal",
        ))

    elif args.config == "default":
        # Small sweep: 3 model sizes x 3 data sizes
        model_sizes = [
            {"d_model": 32, "num_heads": 2, "num_layers": 1, "d_ff": 128, "name": "tiny"},
            {"d_model": 64, "num_heads": 4, "num_layers": 2, "d_ff": 256, "name": "small"},
            {"d_model": 128, "num_heads": 4, "num_layers": 4, "d_ff": 512, "name": "medium"},
        ]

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
        # Full Chinchilla-style sweep: 5 model sizes x 5 data sizes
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
        raise ValueError(f"Unknown config: {args.config}")

    return configs


# ============================================================
# 3. Data Loading
# ============================================================

def get_data_loaders(num_train_samples: int, batch_size: int = 256) -> tuple[DataLoader, DataLoader]:
    """
    Load MNIST with standard preprocessing. Returns train and test loaders.

    Args:
        num_train_samples: Number of training samples to use (subset of full MNIST)
        batch_size: Batch size for DataLoader
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download MNIST if needed
    train_set = torchvision.datasets.MNIST(
        './data', train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.MNIST(
        './data', train=False, download=True, transform=transform
    )

    # Subsample training set if requested
    if num_train_samples < len(train_set):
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
# 4. Learning Rate Scheduler
# ============================================================

def get_lr_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup + cosine decay scheduler (common in scaling law papers)."""
    warmup_steps = total_steps * (warmup_epochs / 5)  # assume ~5 epochs total
    decay_steps = total_steps - warmup_steps

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / max(decay_steps, 1)
            return max(0.1, 0.5 * (1 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================
# 5. Training Loop
# ============================================================

def train_one_epoch(
    model: ScalableVisionTransformer,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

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
    """Evaluate model. Returns (loss, accuracy)."""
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
# 6. Main Experiment Runner
# ============================================================

def run_experiment(cfg: ExperimentConfig, device_override: str = "auto") -> dict[str, Any]:
    """
    Run a single scaling law experiment configuration.

    Returns a dict with all metrics for logging.
    """
    requested = device_override
    if requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)
    torch.manual_seed(cfg.seed)

    print(f"\n{'='*60}")
    print(f"Experiment: {cfg.name}")
    print(f"  d_model={cfg.d_model}, heads={cfg.num_heads}, layers={cfg.num_layers}")
    print(f"  train_samples={cfg.num_train_samples}, epochs={cfg.epochs}")
    print(f"  device={device}")
    print(f"{'='*60}")

    # Data
    train_loader, test_loader = get_data_loaders(cfg.num_train_samples, cfg.batch_size)

    # Model
    model = ScalableVisionTransformer(
        patch_size=cfg.patch_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
    ).to(device)

    param_count = model.param_count()
    flops_per_sample = model.flops_per_sample()
    # Total training FLOPs (forward + backward + optimizer)
    cfg.total_flops = compute_training_flops(
        model, seq_len=model.seq_len,
        num_tokens=cfg.num_train_samples
    )

    print(f"  Parameters: {param_count:,}")
    print(f"  FLOPs/sample: {flops_per_sample:,}")
    print(f"  Total training FLOPs: {cfg.total_flops:,}")

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    total_steps = (cfg.num_train_samples // cfg.batch_size) * cfg.epochs
    scheduler = get_lr_scheduler(optimizer, total_steps, cfg.warmup_epochs)

    # Training loop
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

    # Final results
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

    print(f"\n  ✓ Best validation accuracy: {best_acc:.2f}%")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chinchilla Scaling Law Experiments on MNIST"
    )
    parser.add_argument(
        "--config", type=str, default="default",
        choices=["minimal", "default", "full"],
        help="Experiment sweep configuration preset",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per experiment")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="Device override (auto picks CUDA when available)")
    args = parser.parse_args()

    # Create output directories
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)

    # Get experiment configs
    configs = get_experiment_configs(args)
    print(f"Running {len(configs)} experiment configurations...")

    # Run all experiments
    all_results: list[dict[str, Any]] = []
    for i, cfg in enumerate(configs):
        print(f"\n[{i+1}/{len(configs)}] {cfg.name}")
        result = run_experiment(cfg, args.device)
        all_results.append(result)

    # Save results to CSV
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

    print(f"\nCSV results saved to: {csv_path}")

    # Save full results to JSON
    json_path = RESULTS_DIR / "scaling_laws.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"JSON results saved to: {json_path}")

    # Print summary table
    print(f"\n{'='*80}")
    print(f"SUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Name':<20} {'Params':>10} {'Tokens':>10} {'FLOPs':>15} {'Acc(%)':>8}")
    print(f"{'-'*80}")

    for r in all_results:
        print(f"{r['name']:<20} "
              f"{r['param_count']:>10,} "
              f"{r['num_train_samples']:>10,} "
              f"{r['total_flops']:>15,} "
              f"{r['best_val_accuracy']:>8.2f}")

    print(f"{'='*80}")

    # Generate plots (if matplotlib is available)
    try:
        generate_plots(all_results)
    except ImportError:
        print("\nNote: matplotlib not available, skipping plots.")
    except Exception as e:
        print(f"\nNote: plot generation failed: {e}")

    print("\nDone!")


def generate_plots(results: list[dict[str, Any]]) -> None:
    """Generate scaling law plots."""
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import numpy as np

    names = [r["name"] for r in results]
    params = np.array([r["param_count"] for r in results])
    tokens = np.array([r["num_train_samples"] for r in results])
    flops = np.array([r["total_flops"] for r in results])
    accuracies = np.array([r["best_val_accuracy"] for r in results])

    # Plot 1: Accuracy vs Parameter Count (colored by data fraction)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1a. Accuracy vs Params (by data fraction)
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
            ax.plot(ps, accs, "o-", label=f"data={frac:.0%}", color=color, markersize=4)

    ax.set_xscale("log")
    ax.set_xlabel("Parameter Count")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("Accuracy vs Model Size (by Data Fraction)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 1b. Accuracy vs Data Size (by model size)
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
    ax.set_xlabel("Training Samples")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("Accuracy vs Data Size (by Model)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 1c. Accuracy vs FLOPs
    ax = axes[1, 0]
    scatter = ax.scatter(flops, accuracies, c=params, cmap="viridis", s=30, alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Total Training FLOPs")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("Accuracy vs Compute (colored by params)")
    plt.colorbar(scatter, ax=ax, label="Parameters")
    ax.grid(True, alpha=0.3)

    # 1d. Chinchilla curve: Optimal data per parameter
    ax = axes[1, 1]
    # Fit power law: loss = a * (N^b) * (D^c) where N=params, D=data
    # Using log-log regression
    valid = accuracies > 0
    if valid.sum() >= 3:
        log_params = np.log10(params[valid])
        log_tokens = np.log10(tokens[valid])
        log_acc = np.log10(accuracies[valid] + 1)  # add 1 to avoid log(0)

        design = np.column_stack(
            [log_params, log_tokens, np.ones_like(log_params)]
        )
        coeffs, *_ = np.linalg.lstsq(design, log_acc, rcond=None)
        ax.text(0.05, 0.95,
                f"Power law fit (log-log):\nacc ~ params^{coeffs[0]:.2f} "
                f"× data^{coeffs[1]:.2f}",
                transform=ax.transAxes, fontsize=8,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    ax.scatter(params, tokens, c=accuracies, cmap="viridis", s=30, alpha=0.7, edgecolors="gray")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parameter Count")
    ax.set_ylabel("Training Samples")
    ax.set_title("Chinchilla Space: Params vs Data (colored by accuracy)")
    plt.colorbar(plt.cm.ScalarMappable(cmap="viridis"), ax=ax, label="Accuracy (%)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "scaling_laws.png", dpi=150, bbox_inches="tight")
    print(f"Plots saved to: {PLOTS_DIR / 'scaling_laws.png'}")
    plt.close()


if __name__ == "__main__":
    main()
