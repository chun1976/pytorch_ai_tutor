#!/usr/bin/env python3
"""Step 16 — Metrics: PPL, BPC, EM/F1, rule judge, bootstrap CI."""
from __future__ import annotations

import json
import math
import random
from typing import Iterable

LN2 = math.log(2)


# ---------------------------------------------------------------------------
# 1. Perplexity / bits-per-char
# ---------------------------------------------------------------------------

def perplexity_from_nll(total_nll_nats: float, total_tokens: int) -> float:
    """Compute perplexity from total cross-entropy loss in nats.

    PPL = exp( NLL / tokens )   (when NLL is already a sum, not averaged)
    Returns float('inf') when the exponent would overflow (>50 nats/token).
    """
    if total_tokens <= 0:
        return float("nan")
    avg_nll = total_nll_nats / total_tokens
    if avg_nll > 50:
        return float("inf")
    return math.exp(avg_nll)


def bits_per_char(total_nll_nats: float, total_tokens: int, total_chars: int) -> float:
    """Bits per character.

    Formula:  bpc = NLL_nats / ln(2) / total_chars

    Note: ``total_tokens`` is included in the signature for API consistency
    (used for reporting alongside chars) but does not appear in the formula.
    When total_chars == 0 returns float('nan').
    """
    if total_chars <= 0:
        return float("nan")
    return total_nll_nats / LN2 / total_chars


# ---------------------------------------------------------------------------
# 2. String matching metrics
# ---------------------------------------------------------------------------

def exact_match(preds: Iterable[str], refs: Iterable[str]) -> float:
    """Char-level exact match rate."""
    preds = list(preds)
    refs = list(refs)
    if not refs:
        return float("nan")
    matches = sum(1 for p, r in zip(preds, refs) if p.strip() == r.strip())
    return matches / len(refs)


def _char_f1_single(pred: str, ref: str) -> float:
    """Character-level F1 between two strings (treat each char as a token)."""
    pred_chars = list(pred)
    ref_chars = list(ref)
    pred_set = set(pred_chars)
    ref_set = set(ref_chars)
    tp = len(pred_set & ref_set)
    if tp == 0:
        return 0.0
    prec = tp / len(pred_set)
    rec = tp / len(ref_set)
    return 2 * prec * rec / (prec + rec)


def char_f1(preds: Iterable[str], refs: Iterable[str]) -> float:
    """Mean character-level F1 over paired predictions and references."""
    preds = list(preds)
    refs = list(refs)
    if not refs:
        return float("nan")
    scores = [_char_f1_single(p, r) for p, r in zip(preds, refs)]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# 3. Rule-based judge
# ---------------------------------------------------------------------------

def _char_bigram_overlap(a: str, b: str) -> float:
    """Fraction of bigrams in ``a`` that also appear in ``b``."""
    if not a or len(a) < 2:
        return 0.0
    ab = set(a[i:i+2] for i in range(len(a) - 1))
    if not ab:
        return 0.0
    bb = set(b[i:i+2] for i in range(len(b) - 1))
    common = ab & bb
    return len(common) / len(ab)


def rule_judge(prompt: str, pred: str, ref: str) -> float:
    """Composite 0..1 score: format correctness × character overlap × length ratio.

    Components:
      1. **format** (0 or 1): pred must be non-empty after stripping.
      2. **char-bigram overlap**: normalized bigram Jaccard-like recall.
      3. **length ratio**: min(len_pred, len_ref) / max(len_pred, len_ref),
         penalising extremely long or short outputs.

    Score = format × (0.5 * bigram + 0.5 * length_ratio).
    """
    pred_s = pred.strip()
    ref_s = ref.strip()
    if not pred_s:
        return 0.0
    bigram = _char_bigram_overlap(pred_s, ref_s)
    lp, lr = len(pred_s), len(ref_s)
    if max(lp, lr) == 0:
        length_ratio = 1.0
    else:
        length_ratio = min(lp, lr) / max(lp, lr)
    return 0.5 * bigram + 0.5 * length_ratio


# ---------------------------------------------------------------------------
# 4. Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: list[float],
    n: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean.

    Returns dict with keys:
      - ``mean``: sample mean
      - ``lo``: lower bound (alpha/2 percentile)
      - ``hi``: upper bound (1-alpha/2 percentile)
      - ``unstable``: True when len(values) < 30 (documented heuristic)
    """
    rng = random.Random(seed)
    n_vals = len(values)
    unstable = n_vals < 30
    if n_vals == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "unstable": True}

    mean = sum(values) / n_vals
    if n_vals == 1:
        return {"mean": mean, "lo": mean, "hi": mean, "unstable": True}

    boots: list[float] = []
    for _ in range(n):
        samp = [values[rng.randint(0, n_vals - 1)] for _ in range(n_vals)]
        boots.append(sum(samp) / len(samp))
    boots.sort()
    lo_idx = max(0, int(n * alpha / 2))
    hi_idx = min(n - 1, int(n * (1 - alpha / 2)))
    return {
        "mean": mean,
        "lo": boots[lo_idx],
        "hi": boots[hi_idx],
        "unstable": unstable,
    }


# ---------------------------------------------------------------------------
# 5. Aggregate helper
# ---------------------------------------------------------------------------

def aggregate_metric(values: list[float], ci: bool = True) -> dict[str, float]:
    """Compute mean (+ optional bootstrap CI) for a list of metric values."""
    out: dict[str, float] = {"mean": sum(values) / len(values) if values else float("nan")}
    if ci and values:
        out.update(bootstrap_ci(values))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ppl", "bpc", "em", "f1", "judge", "ci"],
                        default="ppl")
    parser.add_argument("--nll", type=float, default=10.0)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--chars", type=int, default=300)
    args = parser.parse_args()

    if args.mode == "ppl":
        print(f"ppl(nll={args.nll}, tokens={args.tokens}) = "
              f"{perplexity_from_nll(args.nll, args.tokens):.4f}")
    elif args.mode == "bpc":
        print(f"bpc(nll={args.nll}, tokens={args.tokens}, chars={args.chars}) = "
              f"{bits_per_char(args.nll, args.tokens, args.chars):.4f}")
    elif args.mode == "ci":
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        print(json.dumps(bootstrap_ci(vals), indent=2))
    elif args.mode == "em":
        print(f"em(['a','b'],['a','c']) = {exact_match(['a','b'], ['a','c']):.4f}")
    elif args.mode == "f1":
        print(f"char_f1(['a b'],['a b c']) = {char_f1(['a b'], ['a b c']):.4f}")
    elif args.mode == "judge":
        print(f"rule_judge = {rule_judge('', 'hello', 'hello world'):.4f}")
