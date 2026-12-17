#!/usr/bin/env python3
"""Step 18: build a non-repeated corpus for the corpus-scale experiment.

Why this exists instead of reusing `step12/prepare_corpus.py`:
  - `--chars` there is a *floor*: sources larger than the target are never truncated,
  - the validation split is repeated to the target length (wikitext → 5–10 rounds),
    which makes the eval curve periodic and non-comparable.

This builder always produces exactly the requested character budget, with a
disjoint, **non-repeated** validation set. Two sources:

    --source hf      wikitext-2-raw-v1 (needs network; use proxychains if blocked)
    --source local   text/markdown files under --root (e.g. a books/notes directory)

Nothing is written outside --out-dir.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP12 = HERE.parent / "step12"
PROJECT = HERE.parent


def _step12_clean():
    """Reuse Step 12's line cleaner so corpora stay comparable."""
    if "step12_prepare_corpus" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "step12_prepare_corpus", STEP12 / "prepare_corpus.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["step12_prepare_corpus"] = module
        spec.loader.exec_module(module)
    return sys.modules["step12_prepare_corpus"]._clean_line


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def load_hf_lines(limit: int | None = None, config: str = "wikitext-2-raw-v1") -> list[str]:
    from datasets import load_dataset

    last_error: Exception | None = None
    for repo_id in ("Salesforce/wikitext", "wikitext"):
        try:
            dataset = load_dataset(repo_id, config, split="train")
            break
        except Exception as exc:  # datasets>=4 rejects legacy namespace-less id
            last_error = exc
    else:
        raise last_error
    lines: list[str] = []
    for row in dataset["text"]:
        lines.extend(str(row).split("\n"))
        if limit and len(lines) >= limit:
            break
    return lines


TEXT_SUFFIXES = {".md", ".txt", ".markdown", ".rst"}
_SKIP_DIRS = {"node_modules", ".git", "__pycache__", ".env", "dist", "build", "venv"}


def load_local_lines(root: Path, limit_files: int | None = None,
                     max_scan_chars: int = 24_000_000, stride: int = 7) -> list[str]:
    """Stream text files until enough characters are collected.

    Reading 13 GB into memory would OOM, so this stops at ``max_scan_chars`` and
    strides through the file list (every ``stride``-th file) to avoid one book or
    one directory dominating the sample.
    """
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        try:
            if not (2048 <= path.stat().st_size <= 20_000_000):
                continue
        except OSError:
            continue
        files.append(path)
    files.sort()
    if limit_files:
        files = files[:limit_files]
    if stride > 1:
        files = files[::stride]

    print(f"[local] scanning up to {len(files)} files under {root} "
          f"(cap {max_scan_chars:,} chars)")
    lines: list[str] = []
    total = 0
    for path in files:
        if total >= max_scan_chars:
            break
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    lines.append(line)
                    total += len(line) + 1
                    if total >= max_scan_chars:
                        break
        except OSError:
            continue
    print(f"[local] collected {len(lines):,} lines / {total:,} chars")
    return lines


# ---------------------------------------------------------------------------
# Cleaning / splitting
# ---------------------------------------------------------------------------
_ALPHA = re.compile(r"[A-Za-z\u4e00-\u9fff]")


def clean_lines(raw: list[str], min_chars: int = 20, max_chars: int = 500,
                min_alpha_ratio: float = 0.5) -> list[str]:
    cleaner = _step12_clean()
    kept: list[str] = []
    for line in raw:
        line = cleaner(line) if line and line.strip() else None
        if not line:
            continue
        if not (min_chars <= len(line) <= max_chars):
            continue
        ratio = len(_ALPHA.findall(line)) / len(line)
        if ratio < min_alpha_ratio:          # drop code / tables / URLs
            continue
        kept.append(line)
    return kept


def dedupe(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for line in lines:
        key = hashlib.blake2b(line.encode("utf-8"), digest_size=16).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        unique.append(line)
    return unique


def take_until(lines: list[str], target_chars: int) -> list[str]:
    total, chosen = 0, []
    for line in lines:
        total += len(line) + 1
        if total > target_chars:
            break
        chosen.append(line)
    return chosen


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="build a non-repeated corpus")
    parser.add_argument("--source", choices=["hf", "local"], default="hf")
    parser.add_argument("--root", default=None,
                        help="local text root, required for --source local "
                             "(e.g. a directory of .md/.txt books or notes)")
    parser.add_argument("--chars", type=int, default=8_800_000, help="train character budget")
    parser.add_argument("--val-chars", type=int, default=400_000, help="validation budget")
    parser.add_argument("--dev-chars", type=int, default=0,
                        help="3-way split: dev character budget (0 = legacy 98/2 train/val)")
    parser.add_argument("--test-chars", type=int, default=0,
                        help="3-way split: test character budget (requires --dev-chars > 0)")
    parser.add_argument("--out-dir", default=str(HERE / "data" / "corpus"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-config", default="wikitext-2-raw-v1",
                        help="wikitext config: wikitext-2-raw-v1 or wikitext-103-raw-v1")
    parser.add_argument("--max-scan-chars", type=int, default=24_000_000,
                        help="stop reading local files after this many characters")
    parser.add_argument("--stride", type=int, default=7,
                        help="take every Nth local file to spread the sample")
    parser.add_argument("--limit-files", type=int, default=None,
                        help="only scan the first N local files (debug)")
    parser.add_argument("--name", default=None, help="label stored in stats")
    args = parser.parse_args()

    if args.source == "local" and not args.root:
        raise SystemExit("--source local requires --root <dir of .md/.txt files>")
    raw = (load_hf_lines(config=args.hf_config) if args.source == "hf"
           else load_local_lines(Path(args.root), args.limit_files,
                                 args.max_scan_chars, args.stride))
    print(f"[source] {len(raw):,} raw lines")

    cleaned = clean_lines(raw)
    print(f"[clean] {len(cleaned):,} lines kept")
    unique = dedupe(cleaned)
    print(f"[dedupe] {len(unique):,} unique lines, "
          f"{sum(len(l) for l in unique):,} chars")

    rng = random.Random(args.seed)
    rng.shuffle(unique)
    out = Path(args.out_dir)

    if args.dev_chars or args.test_chars:
        if args.dev_chars <= 0 or args.test_chars <= 0:
            raise SystemExit("--dev-chars and --test-chars must both be positive for 3-way split")
        n = len(unique)
        n_dev = int(n * 0.025)
        n_test = int(n * 0.025)
        n_train = n - n_dev - n_test
        if n_train <= 0 or n_dev <= 0 or n_test <= 0:
            raise SystemExit("not enough unique lines for 95/2.5/2.5 three-way split")
        train_pool = unique[:n_train]
        dev_pool = unique[n_train:n_train + n_dev]
        test_pool = unique[n_train + n_dev:]

        train_lines = take_until(train_pool, args.chars)
        dev_lines = take_until(dev_pool, args.dev_chars)
        test_lines = take_until(test_pool, args.test_chars)
        train_chars = sum(len(l) + 1 for l in train_lines)
        dev_chars = sum(len(l) + 1 for l in dev_lines)
        test_chars = sum(len(l) + 1 for l in test_lines)

        for label, got, target in (("train", train_chars, args.chars),
                                   ("dev", dev_chars, args.dev_chars),
                                   ("test", test_chars, args.test_chars)):
            if got < target * 0.95:
                raise SystemExit(
                    f"not enough unique text for {label}: budget {target:,}, "
                    f"available {got:,}. Lower --{label}-chars or add sources."
                    if label != "train" else
                    f"not enough unique text: train budget {target:,}, "
                    f"available {got:,}. Lower --chars or add sources."
                )

        overlaps = {
            "overlap_train_dev": len(set(train_lines) & set(dev_lines)),
            "overlap_train_test": len(set(train_lines) & set(test_lines)),
            "overlap_dev_test": len(set(dev_lines) & set(test_lines)),
        }
        out.mkdir(parents=True, exist_ok=True)
        (out / "train.txt").write_text("\n".join(train_lines), encoding="utf-8")
        (out / "dev.txt").write_text("\n".join(dev_lines), encoding="utf-8")
        (out / "test.txt").write_text("\n".join(test_lines), encoding="utf-8")

        stats = {
            "name": args.name or args.source,
            "source": args.source,
            "source_chars": sum(len(l) for l in unique),
            "unique_lines": len(unique),
            "split": "95/2.5/2.5",
            "train_chars": train_chars,
            "dev_chars": dev_chars,
            "test_chars": test_chars,
            "train_lines": len(train_lines),
            "dev_lines": len(dev_lines),
            "test_lines": len(test_lines),
            "train_repeat_rounds": 1,
            "dev_repeat_rounds": 1,
            "test_repeat_rounds": 1,
            "target_train_chars": args.chars,
            "target_dev_chars": args.dev_chars,
            "target_test_chars": args.test_chars,
            "seed": args.seed,
            **overlaps,
            "overlap_lines": sum(overlaps.values()),
        }
        (out / "corpus_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[write] {out}")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    split = max(1, int(len(unique) * 0.98))
    train_pool, val_pool = unique[:split], unique[split:]

    train_lines = take_until(train_pool, args.chars)
    val_lines = take_until(val_pool, args.val_chars)
    train_chars = sum(len(l) + 1 for l in train_lines)
    val_chars = sum(len(l) + 1 for l in val_lines)

    if train_chars < args.chars * 0.95:
        raise SystemExit(
            f"not enough unique text: train budget {args.chars:,}, "
            f"available {train_chars:,}. Lower --chars or add sources."
        )
    if val_chars < args.val_chars * 0.5:
        print(f"[warn] validation only {val_chars:,} chars (asked {args.val_chars:,}); "
              f"no repetition is allowed, so this is the real size", file=sys.stderr)

    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(train_lines), encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val_lines), encoding="utf-8")

    stats = {
        "name": args.name or args.source,
        "source": args.source,
        "source_chars": sum(len(l) for l in unique),
        "unique_lines": len(unique),
        "train_chars": train_chars,
        "val_chars": val_chars,
        "train_lines": len(train_lines),
        "val_lines": len(val_lines),
        "train_repeat_rounds": 1,
        "val_repeat_rounds": 1,
        "target_train_chars": args.chars,
        "target_val_chars": args.val_chars,
        "seed": args.seed,
        "overlap_lines": len(set(train_lines) & set(val_lines)),
    }
    (out / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[write] {out}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
