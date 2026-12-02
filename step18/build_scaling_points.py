#!/usr/bin/env python3
"""Step 18: build nested corpus points for a data-scaling sweep.

Takes one shuffled pool (built by ``build_corpus.py``) and derives geometric
subsets from it. Everything except the training size is held fixed:

  - the *same* validation file for every point (fixed eval set),
  - the *same* tokenizer (a per-point tokenizer would change the vocabulary and
    confound "more data" with "different tokens"),
  - nested training text (point N ⊂ point 2N), so the only variable is size.

Usage:
    python build_scaling_points.py --pool data/hf10m --chars 1100000 2200000 4400000 8800000
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

from model_moe import build_pair, param_report
from train_compare import load_tokenizer

HERE = Path(__file__).resolve().parent


def take_lines(lines: list[str], target_chars: int) -> list[str]:
    chosen, total = [], 0
    for line in lines:
        total += len(line) + 1
        if total > target_chars:
            break
        chosen.append(line)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="nested corpus points for data scaling")
    parser.add_argument("--pool", required=True, help="directory from build_corpus.py")
    parser.add_argument("--chars", type=int, nargs="+",
                        default=[1_100_000, 2_200_000, 4_400_000, 8_800_000])
    parser.add_argument("--out", default=str(HERE / "data" / "scaling"))
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tokens-per-second", type=float, default=9_100.0,
                        help="measured CPU throughput, used only for the time estimate")
    args = parser.parse_args()

    pool = Path(args.pool)
    pool_train = (pool / "train.txt").read_text(encoding="utf-8").split("\n")
    pool_train = [line for line in pool_train if line]
    pool_chars = sum(len(line) + 1 for line in pool_train)
    tokenizer = load_tokenizer(pool / "tokenizer.json")
    vocab = len(tokenizer)
    val_text = (pool / "val.txt").read_text(encoding="utf-8")
    if pool_chars < max(args.chars):
        print(f"[warn] pool has {pool_chars:,} chars; the largest point will be clamped",
              file=__import__("sys").stderr)

    dense, _ = build_pair(vocab_size=vocab, seq_len=args.seq_len, expert_hidden=128)
    dense_params = param_report(dense)["total"]

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "pool": str(pool),
        "pool_chars": pool_chars,
        "vocab": vocab,
        "val_chars": len(val_text),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "points": [],
    }

    for requested in sorted(args.chars):
        subset = take_lines(pool_train, min(requested, pool_chars))
        text = "\n".join(subset)
        name = f"{len(text) / 1e6:.1f}M"
        point_dir = out_root / name
        point_dir.mkdir(parents=True, exist_ok=True)

        (point_dir / "train.txt").write_text(text, encoding="utf-8")
        shutil.copyfile(pool / "val.txt", point_dir / "val.txt")
        shutil.copyfile(pool / "tokenizer.json", point_dir / "tokenizer.json")

        tokens = len(tokenizer.encode(text))
        steps = math.ceil(tokens / (args.batch_size * args.seq_len))
        tokens_per_param = tokens / dense_params
        stats = {
            "name": name,
            "source_pool": str(pool),
            "train_chars": len(text),
            "train_lines": len(subset),
            "val_chars": len(val_text),
            "tokens": tokens,
            "tokens_per_param_dense": round(tokens_per_param, 2),
            "steps_1_epoch": steps,
            "tokens_seen_at_1_epoch": steps * args.batch_size * args.seq_len,
            "dense_params": dense_params,
            "vocab": vocab,
            "train_repeat_rounds": 1,
            "val_repeat_rounds": 1,
            "estimated_minutes_two_models": round(
                2 * steps * args.batch_size * args.seq_len / args.tokens_per_second / 60, 1
            ),
        }
        (point_dir / "corpus_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["points"].append(stats)
        print(f"[{name}] chars={stats['train_chars']:,} lines={stats['train_lines']:,} "
              f"tokens={tokens:,} t/p={stats['tokens_per_param_dense']} "
              f"steps={steps} est={stats['estimated_minutes_two_models']}min")

    manifest["total_estimated_minutes"] = round(
        sum(point["estimated_minutes_two_models"] for point in manifest["points"]), 1)
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\ntotal estimated (both models): {manifest['total_estimated_minutes']} min")
    print(f"manifest → {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
