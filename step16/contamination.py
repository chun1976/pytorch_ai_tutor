#!/usr/bin/env python3
"""Step 16 — Contamination detection: n-gram overlap between train and eval corpora."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


def _ngrams(text: str, n: int) -> list[str]:
    """Return list of char n-grams. Handles short text gracefully."""
    if n <= 0:
        return []
    return [text[i:i+n] for i in range(max(0, len(text) - n + 1))]


def ngram_overlap(
    train_text: str,
    eval_texts: Iterable[str],
    n: int = 13,
) -> dict:
    """Detect contamination via shared char n-grams.

    Args:
        train_text:    concatenated training corpus (or single document).
        eval_texts:    iterable of eval documents (prompts+refs, or raw texts).
        n:             n-gram length (default 13, matching known literature threshold).

    Returns:
        {
            "overlap_rate": float,         # matched n-grams / total eval n-grams
            "matched_samples": int,        # number of eval texts with >=1 shared n-gram
            "max_common_len": int,         # longest contiguous shared substring length
            "suspicious": list[(i, ngram)], # up to 20 examples
        }
    """
    # Build train n-gram set
    train_ngrams = set(_ngrams(train_text, n))
    if not train_ngrams:
        return {"overlap_rate": 0.0, "matched_samples": 0,
                "max_common_len": 0, "suspicious": []}

    eval_list = list(eval_texts)
    matched_indices: set[int] = set()
    suspicious: list[tuple[int, str]] = []
    total_eval_ngrams = 0
    max_common = 0

    # For contiguous-length tracking, use a simple sliding-window match
    for i, etext in enumerate(eval_list):
        egrams = _ngrams(etext, n)
        total_eval_ngrams += len(egrams)
        common = [g for g in egrams if g in train_ngrams]
        if common:
            matched_indices.add(i)
            for g in common[:3]:  # cap per-sample entries
                if len(suspicious) < 20:
                    suspicious.append((i, g))

        # Compute longest common substring (simplified: check contiguous runs)
        if etext and train_text:
            lcs = _longest_common_substring_len(etext, train_text)
            max_common = max(max_common, lcs)

    rate = len(matched_indices) / max(len(eval_list), 1)
    return {
        "overlap_rate": round(rate, 6),
        "matched_samples": len(matched_indices),
        "max_common_len": max_common,
        "suspicious": suspicious,
    }


def _longest_common_substring_len(a: str, b: str) -> int:
    """DP longest common substring length (O(len(a)*len(b))). Fine for small texts."""
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    # Use rolling array to save memory
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    best = 0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                curr[j] = prev[j-1] + 1
                best = max(best, curr[j])
            else:
                curr[j] = 0
        prev, curr = curr, [0] * (n + 1)
    return best


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Contamination detector")
    parser.add_argument("--train", type=Path, required=True, help="Training corpus .txt")
    parser.add_argument("--eval", type=Path, required=True,
                        help="Eval corpus: .txt or .jsonl (uses prompt+reference)")
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--out", type=Path, default=None, help="JSON output path")
    args = parser.parse_args()

    train_text = args.train.read_text(encoding="utf-8") if args.train.exists() else ""

    if args.eval.suffix == ".jsonl":
        eval_texts: list[str] = []
        with open(args.eval, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Support both Sample dicts and raw strings
                if isinstance(obj, dict):
                    parts = []
                    for key in ("prompt", "reference", "input", "output", "text"):
                        if obj.get(key):
                            parts.append(obj[key])
                    eval_texts.append(" ".join(parts))
                elif isinstance(obj, str):
                    eval_texts.append(obj)
    else:
        eval_path = args.eval
        eval_texts = [eval_path.read_text(encoding="utf-8")] if eval_path.exists() else []

    result = ngram_overlap(train_text, eval_texts, n=args.ngram)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[contamination] wrote {args.out}")


if __name__ == "__main__":
    main()
