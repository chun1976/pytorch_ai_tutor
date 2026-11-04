#!/usr/bin/env python3
"""
Step 12: Prepare corpus for tokenizer training.

Reads from local sources, cleans, deduplicates, splits (train/val),
and repeats to reach target character count.

Usage:
    python prepare_corpus.py [--source local] [--chars 2000000] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Resolve paths relative to this script's parent directory
_SCRIPT_DIR = Path(__file__).parent
_PROJECT_DIR = _SCRIPT_DIR.parent  # torch-ai-tutor root


def _normalize_unicode(text: str) -> str:
    """Normalize Unicode whitespace and characters."""
    # NFKC normalization
    text = text.strip()
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    return text


def _clean_line(line: str) -> str | None:
    """Clean a single line. Returns None if should be dropped."""
    line = _normalize_unicode(line)
    if len(line) < 4:
        return None
    return line


def _read_local_corpus() -> tuple[list[str], dict]:
    """Read sources and return (all_lines, source_stats)."""
    all_lines: list[str] = []
    source_stats: dict[str, int] = {}

    # Source 1: step12/data_sample/sample_corpus.txt
    sample_path = _SCRIPT_DIR / "data_sample" / "sample_corpus.txt"
    if sample_path.exists():
        with open(sample_path, "r", encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        all_lines.extend(lines)
        source_stats["sample_corpus"] = sum(len(l) for l in lines)

    # Source 2: step09/some_real_text.txt
    step09_path = _PROJECT_DIR / "step09" / "some_real_text.txt"
    if step09_path.exists():
        with open(step09_path, "r", encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        all_lines.extend(lines)
        source_stats["step09_some_real_text"] = sum(len(l) for l in lines)

    # Source 3: step11/seed_data/alpaca_seed.jsonl
    step11_path = _PROJECT_DIR / "step11" / "seed_data" / "alpaca_seed.jsonl"
    if step11_path.exists():
        with open(step11_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    # Extract instruction + input + output as readable text
                    parts = []
                    if obj.get("instruction"):
                        parts.append(obj["instruction"])
                    if obj.get("input"):
                        parts.append(obj["input"])
                    if obj.get("output"):
                        parts.append(obj["output"])
                    combined = " ".join(parts)
                    if combined.strip():
                        all_lines.append(combined)
                except json.JSONDecodeError:
                    all_lines.append(line)
        source_stats["step11_alpaca_seed"] = sum(
            len(json.loads(l).get("instruction", "") + json.loads(l).get("output", ""))
            for l in open(step11_path, encoding="utf-8") if l.strip()
        )

    return all_lines, source_stats


def _deduplicate(lines: list[str]) -> list[str]:
    """Remove exact duplicate lines while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            result.append(line)
    return result


def _split_train_val(
    lines: list[str], train_ratio: float = 0.98, seed: int = 42
) -> tuple[list[str], list[str]]:
    """Deterministic split into train/val."""
    import random
    rng = random.Random(seed)
    shuffled = lines[:]
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * train_ratio)
    return shuffled[:split_idx], shuffled[split_idx:]


def _repeat_to_chars(lines: list[str], target_chars: int, source_name: str) -> tuple[list[str], int]:
    """Repeat lines to reach target character count."""
    if not lines:
        return [], 0
    current_text = "\n".join(lines)
    current_chars = len(current_text)
    rounds = 1
    while current_chars < target_chars:
        lines.extend(lines)
        current_text = "\n".join(lines)
        current_chars = len(current_text)
        rounds += 1
        if rounds > 1000:  # safety guard
            break
    return lines, rounds


def prepare_corpus(
    source: str = "local",
    chars: int = 2_000_000,
    seed: int = 42,
    out_dir: str | None = None,
) -> dict:
    """
    Main corpus preparation logic.

    Returns stats dict.
    """
    out = Path(out_dir) if out_dir else (_SCRIPT_DIR / "data")
    out.mkdir(parents=True, exist_ok=True)

    if source == "local":
        raw_lines, source_stats = _read_local_corpus()
    elif source == "hf":
        try:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            raw_lines = [str(line) for line in ds["text"] if line.strip()]
            source_stats = {"hf_wikitext": sum(len(l) for l in raw_lines)}
        except ImportError:
            print("Warning: datasets library not installed, falling back to local sources.", file=sys.stderr)
            raw_lines, source_stats = _read_local_corpus()
    else:
        print(f"Error: unknown source '{source}'", file=sys.stderr)
        sys.exit(1)

    # Clean
    cleaned: list[str] = []
    for line in raw_lines:
        c = _clean_line(line)
        if c is not None:
            cleaned.append(c)

    total_source_chars = sum(len(l) for l in cleaned)
    unique_before_dedup = len(cleaned)

    # Deduplicate
    unique_lines = _deduplicate(cleaned)
    unique_after_dedup = len(unique_lines)

    print(f"Source chars: {total_source_chars:,}")
    print(f"Unique lines (before dedup): {unique_before_dedup}")
    print(f"Unique lines (after dedup): {unique_after_dedup}")

    # Split BEFORE repeating
    train_lines, val_lines = _split_train_val(unique_lines, train_ratio=0.98, seed=seed)

    # Repeat each split to target chars
    print(f"Target chars per split: {chars:,}")
    train_lines, train_rounds = _repeat_to_chars(train_lines, chars, "train")
    val_lines, val_rounds = _repeat_to_chars(val_lines, chars, "val")

    # Write outputs
    train_text = "\n".join(train_lines)
    val_text = "\n".join(val_lines)

    train_path = out / "train.txt"
    val_path = out / "val.txt"
    with open(train_path, "w", encoding="utf-8") as f:
        f.write(train_text)
    with open(val_path, "w", encoding="utf-8") as f:
        f.write(val_text)

    train_chars = len(train_text)
    val_chars = len(val_text)

    stats = {
        "source_chars": total_source_chars,
        "unique_lines_before_dedup": unique_before_dedup,
        "unique_lines_after_dedup": unique_after_dedup,
        "train_chars": train_chars,
        "val_chars": val_chars,
        "train_lines": len(train_lines),
        "val_lines": len(val_lines),
        "train_repeat_rounds": train_rounds,
        "val_repeat_rounds": val_rounds,
        "target_chars": chars,
        "seed": seed,
    }

    stats_path = out / "corpus_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nTrain: {train_chars:,} chars, {len(train_lines)} lines ({train_rounds} rounds)")
    print(f"Val:   {val_chars:,} chars, {len(val_lines)} lines ({val_rounds} rounds)")
    print(f"Stats saved to {stats_path}")

    if train_rounds > 1 or val_rounds > 1:
        print("WARNING: Repetition is only for demo purposes. "
              "Real training uses diverse, non-repeated data.", file=sys.stderr)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare corpus for tokenizer training")
    parser.add_argument("--source", choices=["local", "hf"], default="local", help="Data source")
    parser.add_argument("--chars", type=int, default=2_000_000, help="Target chars per split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    stats = prepare_corpus(
        source=args.source,
        chars=args.chars,
        seed=args.seed,
        out_dir=args.out_dir,
    )

    # Print compression hint
    print(f"\nCorpus stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
