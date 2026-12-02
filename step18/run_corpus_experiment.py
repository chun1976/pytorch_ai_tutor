#!/usr/bin/env python3
"""Step 18: corpus-scale experiment — dense vs MoE at a real tokens/param ratio.

Endpoint t-tests across 3 seeds need ~0.05 nats to detect anything; this runner
instead trains **one pair per seed** and compares the two validation curves
checkpoint by checkpoint (paired differences). With ~16 checkpoints the minimum
detectable effect drops to ~0.01 nats (at the cost of correlated points).

Usage:
    python run_corpus_experiment.py --data-dir data/hf10m --steps 8000 \
        --eval-every 500 --out results/corpus_hf.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from model_moe import build_pair, param_report
from train_compare import PackedDataset, evaluate, load_tokenizer, train

HERE = Path(__file__).resolve().parent


def _t_crit(df: int, alpha: float = 0.05) -> float:
    """Two-sided t critical value, small table (df 1..30) + normal fallback."""
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042,
    }
    if df <= 0:
        return float("nan")
    return table.get(df) or (1.96 if df > 30 else table[min(k for k in table if k >= df)])


def paired_stats(dense_curve: list[dict], moe_curve: list[dict]) -> dict:
    """Align by step and test the per-checkpoint difference (MoE − dense)."""
    dense = {row["step"]: row["val_loss"] for row in dense_curve}
    moe = {row["step"]: row["val_loss"] for row in moe_curve}
    steps = sorted(set(dense) & set(moe))
    diffs = [moe[s] - dense[s] for s in steps]
    gaps = [{"step": s, "dense": dense[s], "moe": moe[s], "delta": round(moe[s] - dense[s], 4)}
            for s in steps]
    if len(diffs) < 2:
        return {"points": gaps, "n": len(diffs), "mean_delta": None}
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    half = _t_crit(len(diffs) - 1) * sd / math.sqrt(len(diffs))
    return {
        "points": gaps,
        "n": len(diffs),
        "mean_delta": round(mean, 4),
        "sd_delta": round(sd, 4),
        "ci95": [round(mean - half, 4), round(mean + half, 4)],
        "verdict": ("moe_better" if mean + half < 0 else
                    "moe_worse" if mean - half > 0 else "no_detectable_difference"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="dense vs MoE learning-curve comparison")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--expert-hidden", type=int, default=128)
    parser.add_argument("--aux-weight", type=float, default=0.03)
    parser.add_argument("--balance-bias", type=float, default=0.02)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--out", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    data_dir = Path(args.data_dir)
    tokenizer = load_tokenizer(Path(args.tokenizer) if args.tokenizer
                               else data_dir / "tokenizer.json")
    train_ds = PackedDataset((data_dir / "train.txt").read_text(encoding="utf-8", errors="ignore"),
                             tokenizer, args.seq_len)
    val_ds = PackedDataset((data_dir / "val.txt").read_text(encoding="utf-8", errors="ignore"),
                           tokenizer, args.seq_len)

    corpus_stats_path = data_dir / "corpus_stats.json"
    corpus_stats = json.loads(corpus_stats_path.read_text()) if corpus_stats_path.exists() else {}

    dense, moe = build_pair(
        d_model=128, n_heads=4, n_layers=2, vocab_size=len(tokenizer),
        seq_len=args.seq_len, n_experts=args.n_experts, top_k=args.top_k,
        expert_hidden=args.expert_hidden, aux_weight=args.aux_weight, seed=args.seed,
    )
    dense_params = param_report(dense)["total"]
    tokens_seen = args.steps * args.batch_size * args.seq_len
    tokens_per_param = tokens_seen / dense_params
    epochs = tokens_seen / train_ds.n_tokens

    print(f"[data] {data_dir}: {train_ds.n_tokens:,} train tokens, "
          f"{val_ds.n_tokens:,} val tokens, vocab={len(tokenizer)}")
    print(f"[budget] steps={args.steps} → {tokens_seen:,} tokens, "
          f"{tokens_per_param:.1f} tokens/param, {epochs:.2f} epochs")

    started = time.perf_counter()
    print("[run] dense …")
    dense_hist = train(dense, train_ds, args.steps, args.batch_size, args.lr, args.seed,
                       val_dataset=val_ds, trace_every=args.eval_every, trace_batches=4)
    print("[run] moe …")
    moe_hist = train(moe, train_ds, args.steps, args.batch_size, args.lr, args.seed,
                     balance_bias=args.balance_bias,
                     val_dataset=val_ds, trace_every=args.eval_every, trace_batches=4)

    dense_final = evaluate(dense, val_ds, args.eval_batches, args.batch_size, args.seed + 1)
    moe_final = evaluate(moe, val_ds, args.eval_batches, args.batch_size, args.seed + 1)
    paired = paired_stats(dense_hist["trace"], moe_hist["trace"])

    payload = {
        "config": {k: v for k, v in vars(args).items() if k not in ("json", "out")},
        "corpus": corpus_stats,
        "data": {"train_tokens": train_ds.n_tokens, "val_tokens": val_ds.n_tokens,
                 "vocab": len(tokenizer), "chars_per_token": round(train_ds.chars_per_token, 3)},
        "budget": {"steps": args.steps, "tokens_seen": tokens_seen,
                   "tokens_per_param": round(tokens_per_param, 2), "epochs": round(epochs, 3)},
        "params": {"dense": param_report(dense), "moe": param_report(moe)},
        "final": {
            "dense": {"val_loss": round(dense_final["val_loss"], 4),
                      "ppl": round(dense_final["ppl"], 3),
                      "bpc": round(dense_final["bpc"], 3)},
            "moe": {"val_loss": round(moe_final["val_loss"], 4),
                    "ppl": round(moe_final["ppl"], 3),
                    "bpc": round(moe_final["bpc"], 3),
                    "balance_ratio": round(moe_final["balance_ratio"], 3),
                    "expert_counts": moe_final["expert_counts"],
                    "drop_rate": round(moe_final["drop_rate"], 5)},
        },
        "curves": {"dense": dense_hist["trace"], "moe": moe_hist["trace"]},
        "paired": paired,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    out = Path(args.out) if args.out else HERE / "results" / f"corpus_{corpus_stats.get('name', 'run')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"\n[final] dense val={payload['final']['dense']['val_loss']} "
          f"moe val={payload['final']['moe']['val_loss']} "
          f"(balance={payload['final']['moe']['balance_ratio']})")
    print(f"[paired] n={paired['n']} mean_delta={paired.get('mean_delta')} "
          f"ci95={paired.get('ci95')} → {paired.get('verdict')}")
    print(f"wall: {payload['elapsed_s']}s → {out}")


if __name__ == "__main__":
    main()
