#!/usr/bin/env python3
"""
Step 12: SFT from pre-trained (or from-scratch) GPT on instruction data.

Two tracks:
  (A) From pre-trained checkpoint → full fine-tuning
  (B) From random init (--from-scratch) → ablation

Dataset format: step11/data/alpaca_style.jsonl
  {instruction, input, output}

Prompt construction:
  - input non-empty:  f"{instruction}\\n\\n输入：{input}\\n\\n输出："
  - input empty:      f"{instruction}\\n\\n输出："
  Full seq = prompt_tokens + output_tokens + [<eos>]
  labels = input_ids with prompt positions set to -100 (completion-only loss)

Usage:
    python sft_from_base.py --pretrained checkpoints/latest.pt --max-steps 100 --device cpu
    python sft_from_base.py --from-scratch --max-steps 100 --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Resolve paths relative to this script's directory
_SCRIPT_DIR = Path(__file__).parent
_PROJECT_DIR = _SCRIPT_DIR.parent  # torch-ai-tutor root
sys.path.insert(0, str(_SCRIPT_DIR))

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
    """Try a tiny matmul on CUDA; fall back to CPU."""
    try:
        x = torch.randn(4, 4).cuda()
        _ = x @ x
        print("Device: CUDA detected (matmul OK)")
        return torch.device("cuda")
    except (RuntimeError, Exception):
        print("Device: falling back to CPU (CUDA unavailable)")
        return torch.device("cpu")


# ============================================================
# SFT Dataset
# ============================================================

@dataclass
class InstructionSample:
    instruction: str
    input: str
    output: str

    @property
    def prompt(self) -> str:
        if self.input.strip():
            return f"{self.instruction}\n\n输入：{self.input}\n\n输出："
        return f"{self.instruction}\n\n输出："

    @property
    def full_text(self) -> str:
        return self.prompt + self.output


class InstructionSFTDataset(Dataset):
    """Instruction SFT dataset from Alpaca-style JSONL.

    Each sample:
      - Build prompt from instruction + input
      - Encode prompt and output separately with BPETokenizer
      - Full sequence = prompt_tokens + output_tokens + [<eos>]
      - labels = input_ids.clone(); prompt positions → -100
      - Truncate to max_seq_len (keep ≥ prompt_len + 1 output token)
      - Pad to max_seq_len with <pad>=0, labels pad → -100
    """

    PAD_ID = 0
    EOS_ID = 2
    IGNORE = -100

    def __init__(
        self,
        data_path: str | Path,
        tokenizer,
        max_seq_len: int = 128,
        seed: int = 42,
        train_indices: Optional[list[int]] = None,
        val_indices: Optional[list[int]] = None,
    ) -> None:
        """Load and optionally pre-split into train/val.

        If ``train_indices``/``val_indices`` are given, use them directly.
        Otherwise shuffle and split 95/5 deterministically.
        """
        self.max_seq_len = max_seq_len
        self.tokenizer = tokenizer
        self.dropped_count = 0

        # Load samples
        with open(data_path, "r", encoding="utf-8") as f:
            raw_lines = [json.loads(line) for line in f if line.strip()]

        # Deterministic shuffle for train/val split
        rng = random.Random(seed)
        rng.shuffle(raw_lines)

        if train_indices is not None and val_indices is not None:
            # External split: indices into the shuffled list
            self.samples: list[InstructionSample] = [
                InstructionSample(**raw_lines[i]) for i in train_indices
            ]
            self._val_samples = [
                InstructionSample(**raw_lines[i]) for i in val_indices
            ]
        else:
            # Internal 95/5 split
            split = int(len(raw_lines) * 0.95)
            self.samples = [
                InstructionSample(**item) for item in raw_lines[:split]
            ]
            self._val_samples = [
                InstructionSample(**item) for item in raw_lines[split:]
            ]

    @property
    def val_samples(self) -> list[InstructionSample]:
        """Expose held-out validation samples for external use."""
        return self._val_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        prompt_ids = self.tokenizer.encode(sample.prompt)
        output_ids = self.tokenizer.encode(sample.output)

        # Full sequence: prompt + output + eos
        seq_ids = prompt_ids + output_ids + [self.EOS_ID]

        prompt_len = len(prompt_ids)

        # Truncate: keep at least prompt + 1 output token
        if len(seq_ids) > self.max_seq_len:
            # Must keep at least prompt_len + 1 token from output
            min_len = prompt_len + 1
            if min_len >= self.max_seq_len:
                # Prompt 本身过长：截断 prompt，至少保留 EOS 作为可训练目标，
                # 避免 labels 全为 -100 导致交叉熵 NaN。
                self.dropped_count += 1
                prompt_ids = prompt_ids[: self.max_seq_len - 1]
                prompt_len = len(prompt_ids)
                seq_ids = prompt_ids + [self.EOS_ID]
            else:
                seq_ids = seq_ids[: self.max_seq_len]

        seq_len = len(seq_ids)
        # Pad to max_seq_len
        padded = seq_ids + [self.PAD_ID] * (self.max_seq_len - seq_len)
        input_ids = torch.tensor(padded, dtype=torch.long)

        # Labels: copy of input_ids, prompt positions → -100
        labels = input_ids.clone()
        labels[:prompt_len] = self.IGNORE
        # Also mask pad positions (PAD_ID=0 must become -100 in labels).
        # Pad positions are those beyond the actual sequence length.
        if seq_len < self.max_seq_len:
            labels[seq_len:] = self.IGNORE

        return {"input_ids": input_ids, "labels": labels}


# ============================================================
# LR Scheduler (cosine decay, no warmup for SFT)
# ============================================================

class CosineScheduler:
    """Cosine decay from peak_lr to min_lr over total_steps."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        peak_lr: float,
        total_steps: int,
        min_fraction: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.total_steps = total_steps
        self.min_lr = peak_lr * min_fraction

    def step(self, step: int) -> float:
        progress = step / max(1, self.total_steps - 1)
        lr = self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
            1 + math.cos(math.pi * progress)
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


# ============================================================
# Validation helper
# ============================================================

def evaluate(model: GPT, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            out = model(ids, labels=labels)
            total += out["loss"].item()
            n += 1
    model.train()
    return total / max(n, 1)


# ============================================================
# Freeze helpers
# ============================================================

def freeze_layers(model: GPT, n_layers: int) -> None:
    """Freeze embeddings and first n_layers decoder blocks."""
    if n_layers <= 0:
        return
    # Freeze embedding
    for param in model.embed.parameters():
        param.requires_grad = False
    # Freeze first n_layers blocks
    for block in model.blocks[:n_layers]:
        for param in block.parameters():
            param.requires_grad = False


# ============================================================
# Main training
# ============================================================

def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device) if args.device != "auto" else auto_detect_device()

    # ── Tokenizer ──────────────────────────────────────────────
    tokenizer_path = Path(args.tokenizer) if Path(args.tokenizer).is_absolute() else _SCRIPT_DIR / args.tokenizer
    if not tokenizer_path.exists():
        print(f"Error: tokenizer not found at {tokenizer_path}", file=sys.stderr)
        print("Run: python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json",
              file=sys.stderr)
        sys.exit(1)
    from tokenizer import BPETokenizer  # noqa: E402
    tokenizer = BPETokenizer.load(str(tokenizer_path))
    vocab_size = max(len(tokenizer), tokenizer.vocab_size)

    # ── Data ───────────────────────────────────────────────────
    data_path = Path(args.data) if Path(args.data).is_absolute() else _PROJECT_DIR / args.data
    if not data_path.exists():
        print(f"Error: data not found at {data_path}", file=sys.stderr)
        print("Run: cd step11 && python prepare_data.py --expand 330", file=sys.stderr)
        sys.exit(1)

    full_ds = InstructionSFTDataset(data_path, tokenizer, max_seq_len=args.max_seq_len, seed=args.seed)
    print(f"Total samples loaded: {len(full_ds)}, val held-out: {len(full_ds._val_samples)}, dropped: {full_ds.dropped_count}")

    train_ds = full_ds

    # Build a lightweight val Dataset that wraps full_ds._val_samples directly
    class _ValDS(Dataset):
        def __init__(self, samples: list, tokenizer, max_seq_len: int) -> None:
            self._samples = samples
            self._tok = tokenizer
            self._max = max_seq_len
        def __len__(self) -> int:
            return len(self._samples)
        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return _make_sample(self._samples[idx], self._tok, self._max)

    def _make_sample(sample: InstructionSample, tok, max_seq_len: int) -> dict[str, torch.Tensor]:
        """Same logic as InstructionSFTDataset.__getitem__ but for a single sample."""
        prompt_ids = tok.encode(sample.prompt)
        output_ids = tok.encode(sample.output)
        seq_ids = prompt_ids + output_ids + [InstructionSFTDataset.EOS_ID]
        prompt_len = len(prompt_ids)
        if len(seq_ids) > max_seq_len:
            min_len = prompt_len + 1
            if min_len >= max_seq_len:
                prompt_ids = prompt_ids[:max_seq_len - 1]
                prompt_len = len(prompt_ids)
                seq_ids = prompt_ids + [InstructionSFTDataset.EOS_ID]
            else:
                seq_ids = seq_ids[:max_seq_len]
        seq_len = len(seq_ids)
        padded = seq_ids + [InstructionSFTDataset.PAD_ID] * (max_seq_len - seq_len)
        input_ids = torch.tensor(padded, dtype=torch.long)
        labels = input_ids.clone()
        labels[:prompt_len] = InstructionSFTDataset.IGNORE
        if seq_len < max_seq_len:
            labels[seq_len:] = InstructionSFTDataset.IGNORE
        return {"input_ids": input_ids, "labels": labels}

    val_ds = _ValDS(full_ds._val_samples, tokenizer, args.max_seq_len)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)

    # ── Model ──────────────────────────────────────────────────
    if args.from_scratch:
        print("Building from-scratch tiny model (SFT ablation)")
        config = GPTConfig(
            d_model=256, n_heads=8, n_layers=4, n_kv_heads=2,
            vocab_size=vocab_size, max_seq_len=args.max_seq_len,
        )
        model = GPT(config)
    else:
        # Load from pretrained checkpoint
        ckpt_path = Path(args.pretrained) if Path(args.pretrained).is_absolute() else _SCRIPT_DIR / args.pretrained
        if not ckpt_path.exists():
            print(f"Error: pretrained checkpoint not found at {ckpt_path}", file=sys.stderr)
            sys.exit(1)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        config_dict = ckpt["config"]
        config = GPTConfig(**config_dict)
        # Override max_seq_len if needed
        if config.max_seq_len < args.max_seq_len:
            config = GPTConfig(
                d_model=config.d_model, n_heads=config.n_heads,
                n_layers=config.n_layers, n_kv_heads=config.n_kv_heads,
                vocab_size=vocab_size, max_seq_len=args.max_seq_len,
                ffn_hidden=config.ffn_hidden, dropout=config.dropout,
                tie_weights=config.tie_weights, norm_type=config.norm_type,
            )
        model = GPT(config)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded pretrained model: {config.d_model}d-{config.n_heads}h-{config.n_layers}L, "
              f"params={model.param_count():,}, tying={config.tie_weights}")
        print(f"  Pretrained val_loss: {ckpt.get('best_val_loss', 'N/A')}")

    model = model.to(device)

    # Freeze layers if requested
    if args.freeze_layers > 0:
        freeze_layers(model, args.freeze_layers)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Freezing {args.freeze_layers} layer(s): trainable={trainable:,}/{total:,}")

    # ── Optimizer + Scheduler ──────────────────────────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=0.01
    )
    total_steps = args.max_steps
    scheduler = CosineScheduler(optimizer, peak_lr=args.lr, total_steps=total_steps)

    # ── Directories ────────────────────────────────────────────
    ckpt_dir = _SCRIPT_DIR / args.checkpoint_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir = _SCRIPT_DIR / args.out_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── Pre-training validation ────────────────────────────────
    print("\n── Evaluating before training ──")
    val_loss_before = evaluate(model, val_loader, device)
    print(f"Val loss (before): {val_loss_before:.4f}")

    # ── Training loop ──────────────────────────────────────────
    records: list[dict] = []
    training_start = time.time()
    last_lr = args.lr
    best_val = val_loss_before
    start_step = 0

    for step in range(1, total_steps + 1):
        model.train()
        step_start = time.time()

        optimizer.zero_grad(set_to_none=True)
        batch = next(iter(train_loader))
        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        out = model(ids, labels=labels)
        loss = out["loss"]
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = scheduler.step(step - 1)
        last_lr = lr
        optimizer.step()

        elapsed = time.time() - step_start
        tokens_seen = step * args.batch_size * args.max_seq_len
        tps = tokens_seen / (time.time() - training_start) if step > 0 else 0

        record = {
            "step": step,
            "loss": round(loss.item(), 6),
            "lr": round(lr, 8),
            "grad_norm": round(grad_norm.item(), 4),
            "tokens_per_sec": round(tps, 1),
        }
        records.append(record)

        if step % 10 == 0:
            print(f"  step {step:>4}  loss={record['loss']:.4f}  "
                  f"lr={record['lr']:.2e}  gnorm={record['grad_norm']:.3f}  "
                  f"tok/s={record['tokens_per_sec']:>8.1f}",
                  flush=True)

        # Save latest checkpoint every 50 steps
        if step % 50 == 0:
            torch.save({
                "model": model.state_dict(),
                "config": asdict(config),
                "step": step,
                "val_loss": best_val,
                "pretrained": str(args.pretrained) if not args.from_scratch else "",
            }, ckpt_dir / "sft.pt")

        # Validation at end
        if step >= total_steps:
            val_loss_after = evaluate(model, val_loader, device)
            print(f"\nVal loss (after): {val_loss_after:.4f}")
            if val_loss_after < best_val:
                best_val = val_loss_after
            record["val_loss"] = round(val_loss_after, 6)

    # ── Final save ─────────────────────────────────────────────
    torch.save({
        "model": model.state_dict(),
        "config": asdict(config),
        "step": total_steps,
        "val_loss": round(best_val, 6),
        "pretrained": str(args.pretrained) if not args.from_scratch else "",
    }, ckpt_dir / "sft.pt")

    # ── Results JSON ───────────────────────────────────────────
    results = {
        "val_loss_before": round(val_loss_before, 6),
        "val_loss_after": round(best_val, 6),
        "total_steps": total_steps,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "dropped_samples": full_ds.dropped_count,
        "from_scratch": args.from_scratch,
        "freeze_layers": args.freeze_layers,
        "records": records,
    }
    results_path = results_dir / "sft.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results → {results_path}")

    # ── Greedy generation on 3 fixed prompts ──────────────────
    print("\n── Greedy generation (32 tokens) ──")
    model.eval()
    prompts = [
        "将以下句子翻译成英语：你好世界",
        "总结一下：人工智能正在改变世界。",
        "写一段关于机器学习的话：",
    ]
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor(tokenizer.encode(p), dtype=torch.long).unsqueeze(0).to(device)
            gen = model.generate(ids, max_new_tokens=32, temperature=0.0)
            decoded = tokenizer.decode(gen[0].tolist())
            print(f"  Prompt: {p}")
            print(f"  Output: {decoded}")
            print()

    total_time = time.time() - training_start
    print(f"Done. {total_steps} steps in {total_time:.1f}s. "
          f"Val loss: {val_loss_before:.4f} → {best_val:.4f}")


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SFT from pre-trained (or from-scratch) GPT on instruction data"
    )
    parser.add_argument("--pretrained", type=str, default="checkpoints/latest.pt",
                        help="Path to pretrained checkpoint (relative to step12)")
    parser.add_argument("--from-scratch", action="store_true",
                        help="Build tiny random model (SFT ablation without pretraining)")
    parser.add_argument("--data", type=str, default="step11/data/alpaca_style.jsonl",
                        help="Path to instruction JSONL data")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer.json",
                        help="Path to tokenizer JSON")
    parser.add_argument("--epochs", type=int, default=1, help="Unused (keep for compat)")
    parser.add_argument("--max-steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--freeze-layers", type=int, default=0,
                        help="Freeze embeddings + first N decoder blocks")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results",
                        help="Directory for results JSON")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory for checkpoint save")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
