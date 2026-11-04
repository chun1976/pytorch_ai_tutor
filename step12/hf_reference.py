#!/usr/bin/env python3
"""
Step 12: Optional HuggingFace reference training run.

Attempts to use transformers + SmolLM-135M as a reference.
If import/download fails, prints a message and exits 0.

Usage:
    python hf_reference.py [--preset tiny] [--max-steps 50]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="HuggingFace reference training")
    parser.add_argument("--preset", choices=["tiny", "small", "base"], default="tiny")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    # Try importing transformers
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, AdamW, get_cosine_schedule_with_warmup
    except ImportError:
        print("transformers not installed — skipping HF reference.")
        print("Install with: pip install transformers")
        sys.exit(0)

    # Try loading model
    model_name = "HuggingFaceTB/SmolLM-135M"
    try:
        print(f"Loading {model_name} ...")
        hf_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        hf_model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        print(f"Failed to load {model_name}: {e}")
        print("Skipping HF reference.")
        sys.exit(0)

    # Load our tokenizer and data
    sys.path.insert(0, str(Path(__file__).parent))
    from tokenizer import BPETokenizer  # noqa: E402
    tokenizer_path = Path(args.checkpoint_dir).parent / "data" / "tokenizer.json"
    if not tokenizer_path.exists():
        print(f"Error: tokenizer not found at {tokenizer_path}")
        sys.exit(1)
    tok = BPETokenizer.load(str(tokenizer_path))

    data_dir = Path(args.checkpoint_dir).parent / "data"
    with open(data_dir / "train.txt", "r", encoding="utf-8") as f:
        train_lines = [l for l in f if l.strip()]
    with open(data_dir / "val.txt", "r", encoding="utf-8") as f:
        val_lines = [l for l in f if l.strip()]

    # Tokenise with HF tokenizer (use ours as a bridge for packing)
    from train_pretrain import PackedDataset  # noqa: E402
    train_ds = PackedDataset(train_lines, tok, seq_len=128)
    val_ds = PackedDataset(val_lines, tok, seq_len=128)
    from torch.utils.data import DataLoader  # noqa: E402
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    device = torch.device("cpu")
    hf_model = hf_model.to(device).eval()  # keep eval, we only do a forward pass per step

    optimizer = AdamW(hf_model.parameters(), lr=2e-4)
    total_steps = args.max_steps
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=5, num_training_steps=total_steps)

    start = time.time()
    records = []
    for step_i in range(total_steps):
        batch_ids, batch_labels = next(iter(train_loader))
        batch_ids = batch_ids.to(device)
        hf_model.train()
        optimizer.zero_grad()
        out = hf_model(input_ids=batch_ids, labels=batch_ids)
        loss = out.loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        records.append({"step": step_i + 1, "loss": loss.item()})
        if (step_i + 1) % 10 == 0:
            elapsed = time.time() - start
            print(f"  step {step_i+1}/{total_steps}  loss={loss.item():.4f}  "
                  f"tok/s={((step_i+1)*4*128)/elapsed:.1f}", flush=True)

    elapsed = time.time() - start
    avg_loss = sum(r["loss"] for r in records) / len(records)
    tokens = total_steps * 4 * 128
    tps = tokens / elapsed

    result = {
        "model": model_name,
        "steps": total_steps,
        "avg_loss": round(avg_loss, 6),
        "tokens_per_sec": round(tps, 1),
        "elapsed_sec": round(elapsed, 2),
        "records": records[:5],  # just first few
    }
    results_dir = Path(args.checkpoint_dir).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "hf_reference.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nHF reference done. avg_loss={avg_loss:.4f}  tok/s={tps:.1f}")
    print(f"Results → {results_dir / 'hf_reference.json'}")


if __name__ == "__main__":
    main()
