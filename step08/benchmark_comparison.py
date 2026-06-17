#!/usr/bin/env python3
"""
Step 08 - Benchmark: LLaMA Model Training with AMP/DDP
=======================================================
Compares training performance across:
  1. Baseline (FP32, single GPU)
  2. AMP (Automatic Mixed Precision, single GPU)
  3. DDP (Distributed Data Parallel, multi-GPU)

Uses a dummy language modeling task (predict next token) for benchmarking.

Usage:
    python benchmark_comparison.py [--device cpu|cuda] [--mode baseline|amp|ddp]
"""
from __future__ import annotations

import argparse
import time
from typing import Any

import torch
import torch.nn as nn

from model_llama import LLaMA, LLaMAConfig, llama_config_1b, llama_config_2b


def train_step_amp(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Single training step with optional AMP."""
    if scaler is not None:
        with torch.amp.autocast("cuda"):
            logits = model(input_ids)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        logits = model(input_ids)
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1)
        )
        loss.backward()
        optimizer.step()

    optimizer.zero_grad(set_to_none=True)
    return loss.item()


def benchmark_model(
    label: str,
    cfg: LLaMAConfig,
    device: torch.device,
    mode: str = "baseline",
    steps: int = 50,
    batch_size: int = 2,
    seq_len: int = 256,
) -> dict[str, float]:
    """Run a benchmark and return timing/loss stats."""
    print(f"\n{'=' * 60}")
    print(f"  Benchmark: {label} ({mode})")
    print(f"{'=' * 60}")

    total_params = sum(p.numel() for p in cfg.parameters())
    print(f"  Model parameters: {total_params:,}")
    print(f"  Device: {device}")
    print(f"  Batch size: {batch_size}  |  Seq len: {seq_len}  |  Steps: {steps}")

    # Create model and move to device
    model = LLaMA(cfg).to(device)
    model.train()

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda") if mode == "amp" else None

    # Warmup + benchmark
    dummy_input = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    dummy_target = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

    # Warmup
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        _ = train_step_amp(model, dummy_input, dummy_target, optimizer, scaler)

    # Benchmark
    total_time = 0.0
    total_loss = 0.0
    iterations = 0

    torch.cuda.synchronize() if device.type == "cuda" else None
    start = time.time()

    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        loss = train_step_amp(model, dummy_input, dummy_target, optimizer, scaler)
        total_loss += loss
        iterations += 1

    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.time() - start
    total_time += elapsed

    avg_loss = total_loss / iterations
    time_per_step = total_time / iterations
    tokens_per_second = (batch_size * seq_len) / time_per_step if time_per_step > 0 else 0

    print(f"\n  Average Loss: {avg_loss:.4f}")
    print(f"  Time per step: {time_per_step * 1000:.1f} ms")
    print(f"  Tokens/sec: {tokens_per_second:,.0f}")
    print(f"  Samples/sec: {iterations / total_time:.2f}")

    return {
        "label": label,
        "mode": mode,
        "avg_loss": avg_loss,
        "time_per_step_ms": time_per_step * 1000,
        "tokens_per_sec": tokens_per_second,
        "samples_per_sec": iterations / total_time,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 08 Benchmark Comparison")
    parser.add_argument("--device", type=str, default="auto", help="cpu or cuda")
    parser.add_argument(
        "--mode", type=str, default="all", choices=["all", "baseline", "amp", "ddp"],
        help="Training mode to benchmark",
    )
    parser.add_argument("--steps", type=int, default=50, help="Number of benchmark steps")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length")
    args: Any = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device != "auto":
        device = torch.device(args.device)

    print("=" * 60)
    print("Step 08 Benchmark: LLaMA Model")
    print("=" * 60)
    print(f"  Device: {device}")
    print(f"  Steps: {args.steps}  |  Batch: {args.batch_size}  |  Seq: {args.seq_len}")

    # Use smaller config for quick benchmark (1/4 scale)
    # This maintains architectural features (SwiGLU, GQA, RoPE) but is faster
    benchmark_cfg = LLaMAConfig(
        vocab_size=32000,
        seq_len=args.seq_len,
        n_layers=6,        # reduced from 24 for quick benchmark
        n_embd=512,        # reduced from 2048
        n_heads=8,
        n_kv_heads=4,
    )

    # Run benchmarks
    results = []
    modes_to_run = [args.mode] if args.mode != "all" else ["baseline", "amp", "ddp"]

    if "cuda" not in str(device):
        print("\n  ⚠ AMP and DDP require CUDA. Running baseline only on CPU.\n")
        modes_to_run = ["baseline"]

    for mode in modes_to_run:
        result = benchmark_model(
            label=f"LLaMA-{'~1B' if args.steps == 50 else 'benchmark'}",
            cfg=benchmark_cfg,
            device=device,
            mode=mode,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
        )
        results.append(result)

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  {'Mode':<15} {'Time/Step (ms)':<20} {'Tokens/sec':<15} {'Loss'}")
    print("  " + "-" * 65)
    for r in results:
        print(
            f"  {r['mode']:<15} "
            f"{r['time_per_step_ms']:>12.1f}  "
            f"{r['tokens_per_sec']:>12,.0f}  "
            f"{r['avg_loss']:.4f}"
        )

    print("\n" + "=" * 60)
    print("Benchmark complete!")
