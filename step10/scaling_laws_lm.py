#!/usr/bin/env python3
"""scaling_laws_lm.py — Language-model scaling experiment runner.

使用 step11/model.py 中的 DecoderOnlyLM 架构，在字符级语言模型任务上
复现 Kaplan / Chinchilla 缩放定律实验。

核心流程：
1. 构建 CharTokenizer + 加载语料
2. 按 preset 定义模型尺寸 × 数据量组合
3. 对每个组合训练 DecoderOnlyLM，记录 train_loss / val_loss
4. 输出 CSV + JSON 结果 + 缩放曲线图

Usage:
    python scaling_laws_lm.py --config minimal --device cpu
    python scaling_laws_lm.py --config default --epochs 3
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

# ── Import step11/model.py via importlib (like tests do) ───────────────
_STEP11_MODEL_PATH = Path(__file__).parent.parent / "step11" / "model.py"
_spec = importlib.util.spec_from_file_location("step11.model", _STEP11_MODEL_PATH)
_step11_mod = importlib.util.module_from_spec(_spec)
sys.modules["step11.model"] = _step11_mod
_spec.loader.exec_module(_step11_mod)

DecoderOnlyLM = _step11_mod.DecoderOnlyLM
DecoderOnlyLMConfig = _step11_mod.DecoderOnlyLMConfig

# ── Local imports ───────────────────────────────────────────────────────
from lm_data import CharTokenizer, build_lm_datasets, load_corpus  # noqa: E402

# ============================================================
# 1. Paths & Config
# ============================================================
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
RESULTS_JSON = RESULTS_DIR / "scaling_laws_lm.json"
RESULTS_CSV = RESULTS_DIR / "scaling_laws_lm.csv"


@dataclass
class RunConfig:
    """单次实验的配置。"""
    name: str
    d_model: int
    n_heads: int
    n_layers: int
    seq_len: int = 128
    data_chars: int = 300_000
    epochs: int = 3
    seed: int = 42
    lr: float = 3e-4
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    batch_size: int = 32
    device: str = "cpu"

    # Computed after run
    param_count: int = field(default=0, init=False)
    flops_per_step: int = field(default=0, init=False)
    train_tokens: int = field(default=0, init=False)
    best_val_loss: float = field(default=float("inf"), init=False)
    final_val_loss: float = field(default=float("inf"), init=False)
    history: list[dict[str, float]] = field(default_factory=list)


# ============================================================
# 2. Experiment Presets
# ============================================================
def get_presets(args: argparse.Namespace) -> list[RunConfig]:
    """返回指定 preset 的 RunConfig 列表。"""
    configs: list[RunConfig] = []

    if args.config == "minimal":
        configs.append(RunConfig(
            name="minimal",
            d_model=64, n_heads=2, n_layers=2,
            data_chars=200_000,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
            device=args.device,
        ))

    elif args.config == "default":
        model_sizes = [
            (64, 2, 2),
            (96, 3, 4),
            (128, 4, 4),
            (192, 4, 6),
        ]
        data_sizes = [300_000, 1_200_000]
        for (d, h, l) in model_sizes:
            for chars in data_sizes:
                configs.append(RunConfig(
                    name=f"d{d}h{h}l{l}_data{chars//1000}k",
                    d_model=d, n_heads=h, n_layers=l,
                    data_chars=chars,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    seed=args.seed,
                    device=args.device,
                ))

    else:
        raise ValueError(f"Unknown config preset: {args.config}")

    return configs


# ============================================================
# 3. Training
# ============================================================
def train_one_epoch(
    model: DecoderOnlyLM,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler,
    device: torch.device,
    grad_clip: float,
    max_steps: int | None = None,
) -> float:
    """训练一个 epoch，返回平均 loss。"""
    model.train()
    total_loss = 0.0
    n_batches = 0
    step = 0

    for batch in loader:
        input_ids = batch.to(device)
        labels = input_ids.clone()

        result = model(input_ids, labels=labels)
        loss = result["loss"]

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1
        step += 1

        if max_steps and step >= max_steps:
            break

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: DecoderOnlyLM,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """评估，返回平均 cross-entropy loss。"""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        input_ids = batch.to(device)
        labels = input_ids.clone()
        result = model(input_ids, labels=labels)
        total_loss += result["loss"].item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def run_experiment(
    cfg: RunConfig,
    tokenizer: CharTokenizer,
    corpus: str,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """运行单次实验，返回结果 dict。"""
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(cfg.seed)

    # 按 data_chars 截取（取前 data_chars 字符用于训练，额外取用于 val）
    # 按 data_chars 截取；若本地语料不足则告警并使用全部
    if len(corpus) < cfg.data_chars:
        print(
            f"[scaling_laws_lm] WARNING: corpus has {len(corpus):,} chars, "
            f"requested {cfg.data_chars:,}; using all available. "
            f"Use --hf-data for a larger corpus."
        )
    text = corpus[: cfg.data_chars]

    train_tokens, val_tokens = build_lm_datasets(
        text, tokenizer, seq_len=cfg.seq_len, val_ratio=0.05
    )

    # 创建 DataLoader
    train_loader = DataLoader(
        train_tokens, batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=False,
    )
    val_loader = DataLoader(
        val_tokens, batch_size=cfg.batch_size * 4, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    # 构建模型（用 tokenizer 的 vocab_size 替换默认 5025）
    model_cfg = DecoderOnlyLMConfig(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=cfg.seq_len,
        apply_lora=False,
    )
    model = DecoderOnlyLM(model_cfg).to(device)

    param_count = model.param_count()
    # FLOPs ≈ 6 * N * seq_len （每个 token 的前向+反向+优化器步）
    flops_per_step = 6 * param_count * cfg.seq_len

    cfg.param_count = param_count
    cfg.flops_per_step = flops_per_step

    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1)
    total_steps_per_epoch = len(train_loader)
    warmup_steps = int(total_steps_per_epoch * cfg.epochs * cfg.warmup_frac)
    total_steps = total_steps_per_epoch * cfg.epochs

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.05, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []
    train_tokens_seen = 0

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, cfg.grad_clip,
            max_steps=max_steps,
        )
        val_loss = evaluate(model, val_loader, device)
        train_tokens_seen += train_tokens.shape[0] * cfg.seq_len

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        print(f"  [{cfg.name}] Epoch {epoch}/{cfg.epochs}: "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

    cfg.best_val_loss = best_val_loss
    cfg.final_val_loss = history[-1]["val_loss"] if history else float("inf")
    cfg.history = history
    cfg.train_tokens = train_tokens_seen

    return {
        "name": cfg.name,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "param_count": param_count,
        "flops_per_step": flops_per_step,
        "data_chars": cfg.data_chars,
        "seq_len": cfg.seq_len,
        "train_tokens": train_tokens_seen,
        "best_val_loss": round(best_val_loss, 4),
        "final_val_loss": round(cfg.final_val_loss, 4),
        "val_ppl": round(math.exp(min(cfg.final_val_loss, 100)), 2),
        "training_history": history,
    }


# ============================================================
# 4. Main
# ============================================================
def select_device(raw: str) -> str:
    """auto → cuda only if available AND smoke conv-free forward succeeds."""
    if raw == "cpu":
        return "cpu"
    if raw == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        print("[scaling_laws_lm] cuda requested but not available, falling back to cpu")
        return "cpu"
    # auto
    if torch.cuda.is_available():
        # smoke test: one forward step of a tiny model
        try:
            cfg = DecoderOnlyLMConfig(d_model=32, n_heads=2, n_layers=1,
                                      vocab_size=10, max_seq_len=8)
            m = DecoderOnlyLM(cfg).cuda()
            x = torch.randint(0, 10, (1, 8)).cuda()
            with torch.no_grad():
                _ = m(x, labels=x)["loss"]
            print("[scaling_laws_lm] CUDA smoke test passed, using cuda")
            return "cuda"
        except Exception as e:
            print(f"[scaling_laws_lm] CUDA smoke test failed ({e}), falling back to cpu")
    print("[scaling_laws_lm] Using cpu (CUDA not available or smoke test failed)")
    return "cpu"


def generate_plots(results: list[dict[str, Any]]) -> None:
    """生成缩放定律图表（matplotlib optional）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[scaling_laws_lm] matplotlib not available, skipping plots")
        return

    params = np.array([r["param_count"] for r in results])
    tokens = np.array([r["train_tokens"] for r in results])
    flops = np.array([r["flops_per_step"] * max(h["epoch"] for h in r["training_history"])
                      for r in results])
    val_losses = np.array([r["best_val_loss"] for r in results])
    data_chars = np.array([r["data_chars"] for r in results])

    # Normalize data_chars to colors
    dc_norm = (data_chars - data_chars.min()) / (data_chars.max() - data_chars.min() + 1e-9)
    colors = plt.cm.viridis(dc_norm)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: val_loss vs params (colored by data size)
    ax = axes[0]
    sc = ax.scatter(params, val_losses, c=dc_norm, cmap="viridis", s=60, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parameter Count")
    ax.set_ylabel("Best Val Loss (cross-entropy)")
    ax.set_title("Val Loss vs Model Size")
    plt.colorbar(sc, ax=ax, label="Data chars (normalized)")
    ax.grid(True, alpha=0.3)

    # Plot 2: val_loss vs tokens (colored by model size)
    ax = axes[1]
    dm_norm = (np.log10(params) - np.log10(params).min()) / (np.log10(params).max() - np.log10(params).min() + 1e-9)
    sc2 = ax.scatter(tokens, val_losses, c=dm_norm, cmap="plasma", s=60, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training Tokens")
    ax.set_ylabel("Best Val Loss")
    ax.set_title("Val Loss vs Data Size")
    plt.colorbar(sc2, ax=ax, label="Params (normalized)")
    ax.grid(True, alpha=0.3)

    # Plot 3: val_loss vs FLOPs
    ax = axes[2]
    sc3 = ax.scatter(flops, val_losses, c=dc_norm, cmap="viridis", s=60, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training FLOPs (per step × epochs)")
    ax.set_ylabel("Best Val Loss")
    ax.set_title("Val Loss vs Compute")
    plt.colorbar(sc3, ax=ax, label="Data chars (normalized)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = PLOTS_DIR / "scaling_laws_lm.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[scaling_laws_lm] Plots saved to {out}")
    plt.close()


def print_summary(results: list[dict[str, Any]]) -> None:
    """打印汇总表格。"""
    print(f"\n{'='*90}")
    print(f"SCALING LAWS LM — SUMMARY")
    print(f"{'='*90}")
    hdr = (f"{'Name':<25} {'Params':>10} {'Tokens':>10} "
           f"{'FLOPs/step':>12} {'Best Val':>10} {'Final Val':>10}")
    print(hdr)
    print("-" * 90)
    for r in results:
        print(
            f"{r['name']:<25} "
            f"{r['param_count']:>10,} "
            f"{r['train_tokens']:>10,} "
            f"{r['flops_per_step']:>12,} "
            f"{r['best_val_loss']:>10.4f} "
            f"{r['final_val_loss']:>10.4f}"
        )
    print("=" * 90)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Language-model scaling law experiments (DecoderOnlyLM)"
    )
    parser.add_argument(
        "--config", type=str, default="default",
        choices=["minimal", "default"],
        help="Experiment preset",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Epochs per run")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=128, help="Sequence length")
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to train on",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--hf-data", action="store_true",
        help="Try downloading wikitext-2 via HuggingFace datasets (default: local corpus)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Optional: limit training steps per epoch (for smoke testing)",
    )
    args = parser.parse_args()

    args.device = select_device(args.device)

    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)

    # Build tokenizer once from full corpus
    print("[scaling_laws_lm] Loading corpus and building tokenizer...")
    corpus = load_corpus(use_hf=args.hf_data)
    tokenizer = CharTokenizer()
    tokenizer.build(corpus)
    print(f"[scaling_laws_lm] Tokenizer vocab_size={tokenizer.vocab_size}")

    # Get configs
    run_configs = get_presets(args)
    print(f"[scaling_laws_lm] Running {len(run_configs)} experiment(s)...")

    all_results: list[dict[str, Any]] = []
    for i, cfg in enumerate(run_configs):
        print(f"\n[{i+1}/{len(run_configs)}] {cfg.name} "
              f"(d={cfg.d_model}, h={cfg.n_heads}, l={cfg.n_layers}, "
              f"data={cfg.data_chars//1000}k, device={cfg.device})")
        result = run_experiment(cfg, tokenizer, corpus, max_steps=args.max_steps)
        all_results.append(result)

    # Save JSON
    with open(RESULTS_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[scaling_laws_lm] Results saved to {RESULTS_JSON}")

    # Save CSV
    csv_fields = [
        "name", "d_model", "n_heads", "n_layers", "param_count",
        "flops_per_step", "data_chars", "seq_len", "train_tokens",
        "best_val_loss", "final_val_loss", "val_ppl",
    ]
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in csv_fields})
    print(f"[scaling_laws_lm] CSV saved to {RESULTS_CSV}")

    print_summary(all_results)

    try:
        generate_plots(all_results)
    except Exception as e:
        print(f"[scaling_laws_lm] Plot generation skipped: {e}")

    print("\nDone!")


if __name__ == "__main__":
    main()
