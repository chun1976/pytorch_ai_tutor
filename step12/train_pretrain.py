#!/usr/bin/env python3
"""
Step 12: Pretraining script for GPT.

Features:
  - PackedDataset: tokenize corpus once, join with EOS, cut into chunks
  - AdamW (betas=(0.9, 0.95), wd=0.1)
  - Warmup 5% + cosine decay to 10% of peak LR
  - Gradient clipping (norm 1.0)
  - Grad accumulation (effective batch = batch_size * grad_accum)
  - z-loss on logits
  - BF16 autocast (CUDA only)
  - Loss-spike rollback (EMA-based)
  - Checkpoint save/resume
  - Token sampling during training
  - TensorBoard-compatible JSON logging
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Import model from same directory
sys.path.insert(0, str(Path(__file__).parent))
from model import GPT, GPTConfig  # noqa: E402


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_detect_device() -> torch.device:
    """Try a tiny matmul on CUDA; fall back to CPU if cuDNN is broken."""
    try:
        x = torch.randn(4, 4).cuda()
        _ = x @ x
        print("Device: CUDA detected (matmul OK)")
        return torch.device("cuda")
    except (RuntimeError, Exception):
        print("Device: falling back to CPU (CUDA unavailable)")
        return torch.device("cpu")


def get_preset(preset: str, vocab_size: int) -> GPTConfig:
    """Return a GPTConfig for the named preset."""
    presets = {
        "tiny":  dict(d_model=256, n_heads=8,  n_layers=4, n_kv_heads=2, vocab_size=vocab_size),
        "small": dict(d_model=384, n_heads=12, n_layers=6, n_kv_heads=4, vocab_size=vocab_size),
        "base":  dict(d_model=512, n_heads=16, n_layers=8, n_kv_heads=4, vocab_size=vocab_size),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Available: {list(presets.keys())}")
    cfg = presets[preset].copy()
    cfg["max_seq_len"] = cfg.pop("max_seq_len", 512)
    return GPTConfig(**cfg)


# z-loss: penalises large logsumexp values (encourages softer logits)
def compute_z_loss(logits: torch.Tensor, weight: float = 1e-4) -> torch.Tensor:
    """Compute z-loss = weight * mean(logsumexp(logits)^2)."""
    # Numerically stable: subtract max before logsumexp
    max_logits = logits.max(dim=-1).values.unsqueeze(-1)       # (B, T, 1)
    z = torch.logsumexp(logits - max_logits, dim=-1) + max_logits.squeeze(-1)
    return weight * (z.pow(2).mean())


# ============================================================
# PackedDataset
# ============================================================

class PackedDataset(Dataset):
    """Tokenise a raw-text corpus once and return fixed-length chunks.

    Each line in the corpus is treated as a document. Documents are
    tokenised individually, concatenated with EOS between them, and then
    cut into contiguous chunks of ``seq_len`` tokens (trailing remainder
    is dropped).
    """

    def __init__(
        self,
        texts: list[str],
        tokenizer,
        seq_len: int,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> None:
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        # Tokenise every document
        all_ids: list[int] = []
        for text in texts:
            tokens = tokenizer.encode(text)
            if not tokens:
                continue
            # Wrap each document with BOS / EOS
            all_ids.extend([bos_id] + tokens + [eos_id])

        # Cut into chunks — drop the tail that doesn't fill a full chunk
        n_chunks = len(all_ids) // seq_len
        self.chunks: list[list[int]] = []
        for i in range(n_chunks):
            self.chunks.append(all_ids[i * seq_len: (i + 1) * seq_len])

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.chunks[idx]
        ids = torch.tensor(chunk, dtype=torch.long)
        return ids, ids  # labels = input_ids (next-token prediction)


# ============================================================
# LR scheduler helpers
# ============================================================

class WarmupCosineScheduler:
    """Warmup (5%) + cosine decay to 10% of peak LR."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        peak_lr: float,
        total_steps: int,
        warmup_fraction: float = 0.05,
        min_fraction: float = 0.10,
    ) -> None:
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.total_steps = total_steps
        self.warmup_steps = max(1, int(total_steps * warmup_fraction))
        self.min_lr = peak_lr * min_fraction

    def step(self, step: int) -> float:
        if step < self.warmup_steps:
            lr = self.peak_lr * (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            lr = self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


def half_lr_and_reload(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    ckpt_path: Path,
    current_lr: float,
    rollback_count: int,
    max_rollback: int = 2,
) -> tuple[GPT, torch.optim.Optimizer, WarmupCosineScheduler, int, float, str]:
    """Reload last checkpoint and halve the current LR.

    Returns updated (model, optimizer, scheduler, rollback_count, new_lr, log_msg).
    """
    if rollback_count >= max_rollback:
        return model, optimizer, scheduler, rollback_count, current_lr, ""

    new_lr = current_lr / 2.0
    # Reload optimizer state from last checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    # Reconstruct scheduler with new peak LR
    scheduler = WarmupCosineScheduler(
        optimizer,
        peak_lr=new_lr,
        total_steps=scheduler.total_steps,
    )
    log_msg = f"  [SPIKE ROLLBACK #{rollback_count + 1}] reloaded checkpoint, LR halved to {new_lr:.2e}"
    return model, optimizer, scheduler, rollback_count + 1, new_lr, log_msg


# ============================================================
# Main training loop
# ============================================================

def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device) if args.device != "auto" else auto_detect_device()

    # Resolve paths relative to this script
    _SCRIPT_DIR = Path(__file__).parent
    tokenizer_path = _SCRIPT_DIR / "data" / "tokenizer.json"
    if not tokenizer_path.exists():
        print(f"Error: tokenizer not found at {tokenizer_path}", file=sys.stderr)
        print("Run: python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json",
              file=sys.stderr)
        sys.exit(1)
    sys.path.insert(0, str(Path(__file__).parent))
    from tokenizer import BPETokenizer  # noqa: E402
    tokenizer = BPETokenizer.load(str(tokenizer_path))

    vocab_size = max(len(tokenizer), tokenizer.vocab_size)  # actual unique symbols

    # Override vocab_size in preset if tokenizer has different size
    preset_cfg = get_preset(args.preset, vocab_size=vocab_size)
    # Ensure max_seq_len matches；CLI 可覆盖 GQA / weight tying 用于消融
    preset_cfg = GPTConfig(
        d_model=preset_cfg.d_model,
        n_heads=preset_cfg.n_heads,
        n_layers=preset_cfg.n_layers,
        vocab_size=vocab_size,
        max_seq_len=args.seq_len,
        n_kv_heads=args.n_kv_heads or preset_cfg.n_kv_heads,
        ffn_hidden=preset_cfg.ffn_hidden,
        dropout=preset_cfg.dropout,
        tie_weights=not args.no_tie,
        norm_type=preset_cfg.norm_type,
    )
    config = preset_cfg

    model = GPT(config).to(device)
    print(f"Model: {config.d_model}d-{config.n_heads}h-{config.n_layers}L, "
          f"params={model.param_count():,}, tying={config.tie_weights}, "
          f"norm={config.norm_type}")

    # Load data
    data_dir = _SCRIPT_DIR / "data"
    with open(data_dir / "train.txt", "r", encoding="utf-8") as f:
        train_lines = [l for l in f if l.strip()]
    with open(data_dir / "val.txt", "r", encoding="utf-8") as f:
        val_lines = [l for l in f if l.strip()]

    train_ds = PackedDataset(train_lines, tokenizer, seq_len=args.seq_len)
    val_ds = PackedDataset(val_lines, tokenizer, seq_len=args.seq_len)
    print(f"Train chunks: {len(train_ds):,}, Val chunks: {len(val_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)

    # Optimiser + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    total_steps = args.epochs * len(train_loader)
    scheduler = WarmupCosineScheduler(optimizer, peak_lr=args.lr, total_steps=total_steps)

    use_amp = device.type == "cuda" and args.bf16
    use_bf16 = use_amp

    # Checkpoint directory (relative to script)
    ckpt_dir = _SCRIPT_DIR / args.checkpoint_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir = _SCRIPT_DIR / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    best_val_loss = float("inf")
    ema_loss = None
    rollback_count = 0
    last_lr = args.lr
    training_start = time.time()

    # Resume
    if args.resume and (ckpt_dir / "latest.pt").exists():
        ckpt = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        # Reconstruct scheduler state
        scheduler = WarmupCosineScheduler(optimizer, peak_lr=args.lr, total_steps=total_steps)
        start_step = ckpt.get("step", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        ema_loss = ckpt.get("ema_loss", None)
        rollback_count = ckpt.get("rollback_count", 0)
        last_lr = ckpt.get("last_lr", args.lr)
        training_start = ckpt.get("training_start", training_start)
        print(f"Resumed from step {start_step}")

    # Fixed prompt for sampling
    sample_prompt = "The quick brown fox"
    sample_ids = torch.tensor(tokenizer.encode(sample_prompt), dtype=torch.long).unsqueeze(0).to(device)

    records: list[dict] = []
    step = start_step

    while step < args.max_steps:
        model.train()
        step_start = time.time()

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        z_loss_accum = 0.0
        n_batches = 0

        for batch_ids, batch_labels in train_loader:
            if step >= args.max_steps:
                break
            batch_ids = batch_ids.to(device)
            batch_labels = batch_labels.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(batch_ids, labels=batch_labels)
                loss = out["loss"]
                z_loss = compute_z_loss(out["logits"], weight=1e-4)
                loss = loss + z_loss

            loss_accum += loss.item()
            z_loss_accum += z_loss.item()
            n_batches += 1

            loss = loss / args.grad_accum
            loss.backward()

            if (n_batches % args.grad_accum == 0) or (step >= args.max_steps):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scheduler.step(step)
                last_lr = scheduler.optimizer.param_groups[0]["lr"]
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                # EMA + spike detection
                ema_loss = loss_accum / n_batches if ema_loss is None else (
                    0.9 * ema_loss + 0.1 * (loss_accum / n_batches)
                )
                current_loss = loss_accum / n_batches

                if step > scheduler.warmup_steps and current_loss > 3.0 * max(ema_loss, 1e-8):
                    model, optimizer, scheduler, rollback_count, last_lr, msg = (
                        half_lr_and_reload(
                            model, optimizer, scheduler,
                            ckpt_dir / "latest.pt", last_lr, rollback_count,
                        )
                    )
                    if msg:
                        print(msg, flush=True)

                # Logging
                elapsed = time.time() - step_start
                tokens_seen = step * args.batch_size * args.seq_len * args.grad_accum
                tps = tokens_seen / (time.time() - training_start) if step > 0 else 0

                record = {
                    "step": step,
                    "train_loss": round(loss_accum / n_batches, 6),
                    "z_loss": round(z_loss_accum / n_batches, 6),
                    "lr": round(last_lr, 8),
                    "grad_norm": round(grad_norm.item(), 4) if hasattr(grad_norm, "item") else round(float(grad_norm), 4),
                    "tokens_per_sec": round(tps, 1),
                    "ema_loss": round(ema_loss, 6),
                }
                records.append(record)
                loss_accum = 0.0
                z_loss_accum = 0.0
                n_batches = 0

                if step % 5 == 0:
                    print(f"  step {step:>5}  loss={record['train_loss']:.4f}  "
                          f"z={record['z_loss']:.6f}  lr={record['lr']:.2e}  "
                          f"gnorm={record['grad_norm']:.3f}  "
                          f"tok/s={record['tokens_per_sec']:>8.1f}",
                          flush=True)

                # Validation
                if step % args.val_every == 0 or step >= args.max_steps:
                    val_loss = _evaluate(model, val_loader, device, use_bf16, max_batches=16)
                    ppl = math.exp(min(val_loss, 100.0))
                    record["val_loss"] = round(val_loss, 6)
                    record["ppl"] = round(ppl, 4)
                    print(f"    val_loss={val_loss:.4f}  ppl={ppl:.2f}", flush=True)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        torch.save({
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": {"peak_lr": args.lr, "total_steps": total_steps},
                            "step": step,
                            "best_val_loss": best_val_loss,
                            "ema_loss": ema_loss,
                            "rollback_count": rollback_count,
                            "last_lr": last_lr,
                            "config": asdict(config),
                            "training_start": training_start,
                        }, ckpt_dir / "best.pt")
                        print(f"    ★ best model saved (val={best_val_loss:.4f})", flush=True)

                # Sampling
                if step % args.sample_every == 0 or step >= args.max_steps:
                    with torch.no_grad():
                        sampled = model.generate(sample_ids, max_new_tokens=32, temperature=0.0)
                    decoded = tokenizer.decode(sampled[0].tolist())
                    record["sample"] = decoded
                    print(f"    sample: {decoded[:100]}", flush=True)

                # Save latest checkpoint
                torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": {"peak_lr": args.lr, "total_steps": total_steps},
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "ema_loss": ema_loss,
                    "rollback_count": rollback_count,
                    "last_lr": last_lr,
                    "config": asdict(config),
                    "training_start": training_start,
                }, ckpt_dir / "latest.pt")

        # Epoch boundary summary
        epoch_num = step // len(train_loader) + 1
        print(f"[Epoch {epoch_num}] step={step}/{args.max_steps}  "
              f"loss={records[-1]['train_loss']:.4f}  "
              f"lr={records[-1]['lr']:.2e}",
              flush=True)

    # Final results dump
    results_path = results_dir / "pretrain.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"records": records, "config": asdict(config),
                   "total_steps": step, "best_val_loss": best_val_loss},
                  f, indent=2)
    print(f"\nDone. {step} steps. Results → {results_path}")


def _evaluate(
    model: GPT, loader: DataLoader, device: torch.device, use_bf16: bool, max_batches: int = 32
) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for i, (batch_ids, batch_labels) in enumerate(loader):
            if i >= max_batches:
                break
            batch_ids = batch_ids.to(device)
            batch_labels = batch_labels.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(batch_ids, labels=batch_labels)
            total_loss += out["loss"].item()
            n += 1
    model.train()
    return total_loss / max(n, 1)


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="GPT pretraining script")
    parser.add_argument("--preset", choices=["tiny", "small", "base"], default="tiny")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4,
                        help="Gradient accumulation steps (effective_batch = batch_size * grad_accum)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="directory for pretrain.json (relative to step12/)")
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--val-every", type=int, default=20)
    parser.add_argument("--bf16", action="store_true", help="Use BF16 autocast on CUDA")
    parser.add_argument("--n-kv-heads", type=int, default=None,
                        help="覆盖 GQA 的 KV 头数（默认取 preset；设为 n_heads 即 MHA）")
    parser.add_argument("--no-tie", action="store_true",
                        help="关闭 weight tying（用于消融）")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
