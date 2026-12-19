#!/usr/bin/env python3
"""#21 domain corpus: clean and split IMDb reviews without overlap/repetition.

Pre-registered in docs/research/domain-distillation.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def clean_review(text: str) -> str:
    text = BR_RE.sub(" ", str(text))
    text = WS_RE.sub(" ", text).strip()
    return text


def _take_until(lines: list[str], target_chars: int) -> tuple[list[str], int]:
    total = 0
    chosen: list[str] = []
    for line in lines:
        total += len(line) + 1
        if total > target_chars:
            break
        chosen.append(line)
    return chosen, sum(len(l) + 1 for l in chosen)


def make_splits(train_reviews: list[str], test_reviews: list[str], *,
                train_chars: int = 8_800_000, dev_chars: int = 400_000,
                test_chars: int = 400_000, seed: int = 42) -> dict:
    """Clean/dedupe then deterministic non-overlapping train/dev/test split."""
    seen: set[str] = set()
    unique_train: list[str] = []
    for raw in train_reviews:
        text = clean_review(raw)
        if not text or text in seen:
            continue
        seen.add(text)
        unique_train.append(text)
    unique_test: list[str] = []
    for raw in test_reviews:
        text = clean_review(raw)
        if not text or text in seen:
            continue
        seen.add(text)
        unique_test.append(text)

    rng = random.Random(seed)
    rng.shuffle(unique_train)

    dev_lines, dev_actual = _take_until(unique_train, dev_chars)
    remaining = unique_train[len(dev_lines):]
    train_lines, train_actual = _take_until(remaining, train_chars)
    test_lines, test_actual = _take_until(unique_test, test_chars)

    for label, got, target in (("train", train_actual, train_chars),
                               ("dev", dev_actual, dev_chars),
                               ("test", test_actual, test_chars)):
        if got < target * 0.95:
            raise ValueError(
                f"insufficient domain corpus for {label}: got {got:,} chars, "
                f"need >= {int(target * 0.95):,} (target {target:,}); "
                "refusing to shrink budget or substitute data"
            )

    train_set, dev_set, test_set = set(train_lines), set(dev_lines), set(test_lines)
    overlaps = {
        "overlap_train_dev": len(train_set & dev_set),
        "overlap_train_test": len(train_set & test_set),
        "overlap_dev_test": len(dev_set & test_set),
    }
    if any(overlaps.values()):
        raise ValueError(f"split overlap detected: {overlaps}")

    return {
        "train_lines": train_lines,
        "dev_lines": dev_lines,
        "test_lines": test_lines,
        "stats": {
            "source": "stanfordnlp/imdb",
            "raw_train_reviews": len(train_reviews),
            "raw_test_reviews": len(test_reviews),
            "unique_train_reviews": len(unique_train),
            "unique_test_reviews": len(unique_test),
            "split": "train/dev/test",
            "seed": seed,
            "train_chars": train_actual,
            "dev_chars": dev_actual,
            "test_chars": test_actual,
            "train_lines": len(train_lines),
            "dev_lines": len(dev_lines),
            "test_lines": len(test_lines),
            "target_train_chars": train_chars,
            "target_dev_chars": dev_chars,
            "target_test_chars": test_chars,
            **overlaps,
            "overlap_lines": sum(overlaps.values()),
        },
    }


def load_imdb_reviews(split: str) -> list[str]:
    from datasets import load_dataset

    errors = []
    for config in ("plain_text", None):
        try:
            if config is not None:
                ds = load_dataset("stanfordnlp/imdb", config, split=split)
            else:
                ds = load_dataset("stanfordnlp/imdb", split=split)
            return [str(row) for row in ds["text"]]
        except Exception as exc:  # try alternate HF config, keep last error
            errors.append(f"{config}: {exc}")
    raise RuntimeError("failed to load stanfordnlp/imdb: " + " | ".join(errors))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="#21 IMDb domain corpus builder")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--train-chars", type=int, default=8_800_000)
    parser.add_argument("--dev-chars", type=int, default=400_000)
    parser.add_argument("--test-chars", type=int, default=400_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="imdb_reviews_domain")
    args = parser.parse_args()

    raw_train = load_imdb_reviews("train")
    raw_test = load_imdb_reviews("test")
    try:
        splits = make_splits(
            raw_train, raw_test, train_chars=args.train_chars,
            dev_chars=args.dev_chars, test_chars=args.test_chars, seed=args.seed,
        )
    except ValueError as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "dev", "test"):
        lines = splits[f"{name}_lines"]
        (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stats = splits["stats"]
    stats["name"] = args.name
    stats["sha256"] = {
        name: sha256_file(out / name) for name in ("train.txt", "dev.txt", "test.txt")
    }
    stats["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
