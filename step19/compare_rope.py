#!/usr/bin/env python3
"""Step 19: compare RoPE extension methods on the frozen needle model.

Protocol:
  - same weights (the needle fine-tune), same prompts (seeded), same depths
  - only the RoPE tables change
  - sanity check at the trained length (512), measurement at 2048

Pass criterion (from the chapter spec): best method improves 2048 retrieval by
>= 15 percentage points over the raw-RoPE baseline.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from needle import accuracy, bucket_accuracy
from rope_ext import extend_rope
from train_needle import load_model

HERE = Path(__file__).resolve().parent
METHODS = ("raw", "pi", "ntk", "yarn")


def main() -> None:
    parser = argparse.ArgumentParser(description="RoPE extension comparison")
    parser.add_argument("--checkpoint", default=str(HERE / "checkpoints" / "needle512.pt"))
    parser.add_argument("--trained-len", type=int, default=512)
    parser.add_argument("--target-len", type=int, default=2048)
    parser.add_argument("--n-per-depth", type=int, default=20)
    parser.add_argument("--task", choices=["needle", "bucket"], default="needle")
    parser.add_argument("--n-buckets", type=int, default=8)
    parser.add_argument("--n-values", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results" / "rope.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model, _, config = load_model(Path(args.checkpoint))
    vocab = config.vocab_size
    factor = args.target_len / args.trained_len

    started = time.perf_counter()
    results = {}
    for method in METHODS:
        info = extend_rope(model, method, factor, args.target_len,
                           trained_len=args.trained_len)
        if args.task == "bucket":
            short = bucket_accuracy(model, args.trained_len, n_buckets=args.n_buckets,
                                    n_per_bucket=args.n_per_depth, vocab_size=vocab,
                                    seed=args.seed)
            long = bucket_accuracy(model, args.target_len, n_buckets=args.n_buckets,
                                   n_per_bucket=args.n_per_depth, vocab_size=vocab,
                                   seed=args.seed)
        else:
            short = accuracy(model, args.trained_len, n_per_depth=args.n_per_depth,
                             vocab_size=vocab, seed=args.seed, n_values=args.n_values)
            long = accuracy(model, args.target_len, n_per_depth=args.n_per_depth,
                            vocab_size=vocab, seed=args.seed, n_values=args.n_values)
        results[method] = {"short": short, "long": long, "ropes": info}
        detail = long.get("per_bucket", long.get("per_depth"))
        print(f"[{method:>4}] 512={short['macro']:.3f} "
              f"{args.target_len}={long['macro']:.3f} detail={detail}")

    baseline = results["raw"]["long"]["macro"]
    deltas = {m: round(results[m]["long"]["macro"] - baseline, 4) for m in METHODS}
    best = max(METHODS, key=lambda m: results[m]["long"]["macro"])
    payload = {
        "checkpoint": str(args.checkpoint),
        "trained_len": args.trained_len,
        "target_len": args.target_len,
        "factor": factor,
        "n_per_depth": args.n_per_depth,
        "results": results,
        "baseline_raw_2048": baseline,
        "delta_vs_raw": deltas,
        "best_method": best,
        "best_gain_pp": round(deltas[best] * 100, 2),
        "passes_15pp": deltas[best] >= 0.15,
        "short_context_drop": {
            m: round(results[m]["short"]["macro"] - results["raw"]["short"]["macro"], 4)
            for m in METHODS
        },
        "elapsed_s": round(time.perf_counter() - started, 1),
        "note": "training-free extrapolation: weights are frozen, only RoPE tables change",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"\nbaseline raw@2048 = {baseline:.3f}")
    for method in METHODS:
        print(f"{method:>4}  Δ2048 = {deltas[method] * 100:+6.1f} pp   "
              f"Δ512 = {payload['short_context_drop'][method] * 100:+6.1f} pp")
    print(f"best={best} gain={payload['best_gain_pp']}pp "
          f"→ {'PASS' if payload['passes_15pp'] else 'FAIL'} (target ≥15pp)")
    print(f"wall {payload['elapsed_s']}s → {out}")


if __name__ == "__main__":
    main()
