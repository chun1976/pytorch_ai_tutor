#!/usr/bin/env python3
"""Step 19: teach a Step 12 checkpoint the needle task *inside* its window.

The point is to create a skill that exists at the trained length (512), so that
later a drop at 2048 can only be blamed on positional extrapolation. Weights are
frozen afterwards; ``compare_rope.py`` only swaps RoPE tables.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch

from needle import accuracy, answer_logits, bucket_accuracy, make_batch, make_bucket_batch

HERE = Path(__file__).resolve().parent
STEP12 = HERE.parent / "step12"


def step12_model_module():
    if "step12_model" in __import__("sys").modules:
        return __import__("sys").modules["step12_model"]
    spec = importlib.util.spec_from_file_location("step12_model", STEP12 / "model.py")
    module = importlib.util.module_from_spec(spec)
    __import__("sys").modules["step12_model"] = module
    spec.loader.exec_module(module)
    return module


def load_model(checkpoint: Path):
    module = step12_model_module()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = module.GPTConfig(**ckpt["config"])
    model = module.GPT(config)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, ckpt, config


def main() -> None:
    parser = argparse.ArgumentParser(description="fine-tune a checkpoint on the needle task")
    parser.add_argument("--checkpoint", default=str(STEP12 / "checkpoints" / "best.pt"))
    parser.add_argument("--init", default=None,
                        help="optional needle checkpoint to continue from (curriculum)")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--n-values", type=int, default=16,
                        help="size of the needle answer set (retrieval stays the hard part)")
    parser.add_argument("--task", choices=["needle", "bucket"], default="needle",
                        help="bucket = position-dependent variant (query selects an eighth)")
    parser.add_argument("--n-buckets", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "checkpoints" / "needle512.pt"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model, ckpt, config = load_model(Path(args.checkpoint))
    if args.init:
        init_state = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(init_state["model"], strict=True)
        print(f"[init] continued from {args.init}")
    if config.max_seq_len < args.seq_len:
        raise SystemExit(f"checkpoint max_seq_len={config.max_seq_len} < {args.seq_len}")

    vocab = config.vocab_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    generator = torch.Generator().manual_seed(args.seed)
    started = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        if args.task == "bucket":
            bucket = int(torch.randint(0, args.n_buckets, (1,), generator=generator))
            ids, labels = make_bucket_batch(args.batch_size, args.seq_len, bucket, vocab,
                                            generator, n_buckets=args.n_buckets)
            where = f"bucket={bucket}"
        else:
            depth = float(torch.rand(1, generator=generator).item())
            ids, labels = make_batch(args.batch_size, args.seq_len, depth, vocab, generator,
                                     n_values=args.n_values)
            where = f"depth={depth:.2f}"
        out = model(ids, labels)
        loss = out["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                prediction = answer_logits(model(ids)["logits"]).argmax(dim=-1)
                train_acc = float((prediction == labels[:, -1]).float().mean())
            print(f"step {step:>4}/{args.steps} loss={float(loss.detach()):.4f} "
                  f"train_acc={train_acc:.2f} {where}")

    elapsed = time.perf_counter() - started
    model.eval()
    if args.task == "bucket":
        short = bucket_accuracy(model, args.seq_len, n_buckets=args.n_buckets,
                                n_per_bucket=args.eval_samples, vocab_size=vocab,
                                seed=args.seed + 1)
    else:
        short = accuracy(model, args.seq_len, n_per_depth=args.eval_samples, vocab_size=vocab,
                         seed=args.seed + 1, n_values=args.n_values)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": ckpt["config"],
        "step": args.steps,
        "needle_task": {"task": args.task, "key_id": 1, "query_id": 2,
                        "trained_len": args.seq_len, "n_values": args.n_values,
                        "n_buckets": args.n_buckets if args.task == "bucket" else None},
        "short_accuracy": short,
    }, out_path)

    payload = {
        "checkpoint": str(args.checkpoint),
        "steps": args.steps,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "train_seconds": round(elapsed, 1),
        "short_accuracy": short,
        "saved": str(out_path),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        detail = short.get("per_bucket", short.get("per_depth"))
        print(f"\n{args.seq_len}-length accuracy macro={short['macro']:.3f} {detail}")
        print(f"wall {elapsed:.0f}s → {out_path}")


if __name__ == "__main__":
    main()
