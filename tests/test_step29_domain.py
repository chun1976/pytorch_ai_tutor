#!/usr/bin/env python3
"""Step 29 (#21): domain corpus cleaning/splitting and domain distillation helpers."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_STEP29 = Path(__file__).parent.parent / "step29"
if str(_STEP29) not in sys.path:
    sys.path.insert(0, str(_STEP29))

import domain_corpus  # noqa: E402
import domain_distill  # noqa: E402


def test_clean_review_removes_br_and_collapses_whitespace():
    raw = "Great <br />movie<br/>with\tspaces\n\nand  more <BR /> lines "
    assert domain_corpus.clean_review(raw) == "Great movie with spaces and more lines"
    assert domain_corpus.clean_review("  <br />  ") == ""


def test_make_splits_cleans_dedupes_and_has_zero_overlap():
    raw_train = [f"train review number {i:04d} " + "word " * 12 for i in range(200)]
    raw_test = [f"test review number {i:04d} " + "word " * 12 for i in range(100)]
    # duplicate one train review and inject <br /> into another
    raw_train.append(raw_train[3])
    raw_train[5] = raw_train[5].replace("word ", "word <br />", 1)
    sample = domain_corpus.clean_review(raw_train[0])
    step = len(sample) + 1
    stats = domain_corpus.make_splits(
        raw_train, raw_test,
        train_chars=step * 40, dev_chars=step * 5, test_chars=step * 5, seed=42,
    )
    s = stats["stats"]
    assert s["train_chars"] >= step * 40 * 0.95
    assert s["dev_chars"] >= step * 5 * 0.95
    assert s["test_chars"] >= step * 5 * 0.95
    assert s["overlap_lines"] == 0
    assert s["unique_train_reviews"] == 200          # duplicate removed
    assert len(stats["train_lines"]) == 40
    assert len(stats["dev_lines"]) == 5
    assert len(stats["test_lines"]) == 5
    assert all("<br" not in line.lower() for split in ("train_lines", "dev_lines", "test_lines")
               for line in stats[split])


def test_make_splits_refuses_insufficient_budget():
    train = [f"small review {i} " + "x" * 20 for i in range(5)]
    test = [f"test review {i} " + "x" * 20 for i in range(5)]
    with pytest.raises(ValueError, match="insufficient domain corpus"):
        domain_corpus.make_splits(
            train, test, train_chars=1_000_000, dev_chars=500_000,
            test_chars=500_000, seed=42,
        )


def test_overall_verdict_taxonomy():
    confirmed = {"verdict": "confirmed"}
    not_confirmed = {"verdict": "inconclusive"}
    assert domain_distill.overall_verdict(False, confirmed, confirmed) == "manipulation_failed"
    assert domain_distill.overall_verdict(True, confirmed, confirmed) == "confirmed"
    assert domain_distill.overall_verdict(True, confirmed, not_confirmed) == "not_confirmed"
    refuted = {"verdict": "refuted"}
    assert domain_distill.overall_verdict(True, refuted, confirmed) == "not_confirmed"


def test_pooled_ce_delta_and_ppl_from_blocks():
    base = {42: [1.0, 1.0, 1.0, 1.0], 43: [2.0, 2.0, 2.0, 2.0]}
    other = {42: [0.5, 0.5, 0.5, 0.5], 43: [1.5, 1.5, 1.5, 1.5]}
    delta = domain_distill.pooled_ce_delta(base, other, rounds=100)
    assert delta["mean"] == pytest.approx(-0.5)
    assert delta["ci95"] == [pytest.approx(-0.5), pytest.approx(-0.5)]
    assert delta["per_seed"]["42"]["mean"] == pytest.approx(-0.5)
    assert domain_distill.ppl_from_blocks({42: [math.log(2), math.log(2)]}) == pytest.approx(2.0)
