#!/usr/bin/env python3
"""Tests for Step 18 corpus tooling: builder filters + paired curve comparison.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step18_corpus.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP18 = _PROJECT_ROOT / "step18"
if str(_STEP18) not in sys.path:
    sys.path.insert(0, str(_STEP18))

from build_corpus import clean_lines, dedupe, take_until  # noqa: E402
from build_scaling_points import take_lines  # noqa: E402
from run_corpus_experiment import paired_stats, _t_crit  # noqa: E402


# ---------------------------------------------------------------------------
# Corpus filters
# ---------------------------------------------------------------------------
def test_clean_lines_drops_short_and_symbolic():
    raw = [
        "Short.",                                    # too short
        "A perfectly ordinary prose sentence that should survive the filter.",
        "| cell | cell | cell | 123 | 456 |",        # low alpha ratio
        "混合中英文的一段正常文本，长度也足够通过过滤器的要求。",
        "",                                          # empty
    ]
    kept = clean_lines(raw)
    assert len(kept) == 2
    assert all(len(line) >= 20 for line in kept)


def test_clean_lines_caps_line_length():
    long_line = "word " * 400
    assert clean_lines([long_line], max_chars=500) == []


def test_dedupe_is_order_preserving():
    lines = ["alpha beta gamma delta epsilon", "alpha beta gamma delta epsilon", "zeta eta theta iota kappa"]
    unique = dedupe(lines)
    assert unique == ["alpha beta gamma delta epsilon", "zeta eta theta iota kappa"]


def test_take_until_respects_budget():
    lines = ["x" * 100 for _ in range(10)]        # 101 chars each with newline
    chosen = take_until(lines, 350)
    assert len(chosen) == 3                         # 303 ≤ 350 < 404
    assert sum(len(l) + 1 for l in chosen) <= 350


def test_take_until_can_return_empty():
    assert take_until(["x" * 100], 10) == []


# ---------------------------------------------------------------------------
# Paired curve statistics
# ---------------------------------------------------------------------------
def _curve(values, every=100):
    return [{"step": (i + 1) * every, "val_loss": v} for i, v in enumerate(values)]


def test_paired_stats_detects_moe_better():
    dense = _curve([4.0, 3.8, 3.6, 3.5, 3.4])
    moe = _curve([3.9, 3.7, 3.5, 3.4, 3.3])
    report = paired_stats(dense, moe)
    assert report["n"] == 5
    assert report["mean_delta"] == pytest.approx(-0.1)
    assert report["verdict"] == "moe_better"


def test_paired_stats_detects_moe_worse():
    dense = _curve([4.0, 3.8, 3.6, 3.5, 3.4])
    moe = _curve([4.1, 3.9, 3.7, 3.6, 3.5])
    assert paired_stats(dense, moe)["verdict"] == "moe_worse"


def test_paired_stats_flat_curves_are_noise():
    dense = _curve([4.0, 3.80, 3.600, 3.50, 3.40])
    moe = _curve([4.001, 3.799, 3.601, 3.499, 3.402])
    report = paired_stats(dense, moe)
    assert report["verdict"] == "no_detectable_difference"
    assert report["ci95"][0] <= 0 <= report["ci95"][1]


def test_paired_stats_needs_overlapping_points():
    dense = _curve([4.0])
    moe = _curve([3.9])
    report = paired_stats(dense, moe)
    assert report["n"] == 1
    assert report["mean_delta"] is None


def test_t_critical_table():
    assert _t_crit(1) == pytest.approx(12.706)
    assert _t_crit(10) == pytest.approx(2.228)
    assert _t_crit(100) == pytest.approx(1.96)
    assert _t_crit(0) != _t_crit(0)     # NaN for degenerate df


def test_scaling_points_are_nested():
    """The sweep relies on small ⊂ large; otherwise scale and distribution move together."""
    pool = [f"line {i} " + "x" * 80 for i in range(200)]
    small = take_lines(pool, 2_000)
    large = take_lines(pool, 8_000)
    assert large[:len(small)] == small
    assert sum(len(l) + 1 for l in small) <= 2_000
    assert sum(len(l) + 1 for l in large) <= 8_000


def test_scaling_points_grow_monotonically():
    pool = [f"line {i} " + "y" * 80 for i in range(200)]
    sizes = [1_000, 2_000, 4_000, 8_000]
    counts = [len(take_lines(pool, size)) for size in sizes]
    assert counts == sorted(counts)
    assert len(set(counts)) > 1


# ---------------------------------------------------------------------------
# Scaling-law fit
# ---------------------------------------------------------------------------
from fit_scaling_moe import find_crossover, fit_power_law  # noqa: E402


def test_power_law_fit_recovers_known_curve():
    tokens = [10 ** (3 + i * 0.5) for i in range(4)]
    losses = [2.0 + 10.0 * d ** -0.3 for d in tokens]
    fit = fit_power_law(tokens, losses)
    assert fit["alpha"] == pytest.approx(0.3, abs=0.02)
    assert fit["a"] == pytest.approx(10.0, rel=0.15)
    assert fit["linf"] == pytest.approx(2.0, abs=0.1)
    assert fit["r2"] > 0.999


def test_crossover_found_between_crossing_curves():
    # Crossing at D ≈ 1e4: 40·D^-0.6 = 1·D^-0.2 → D = (1/40)^(-2.5)
    tokens = [10 ** (3 + i * 1.0) for i in range(4)]
    dense = [2.0 + 40.0 * d ** -0.6 for d in tokens]
    moe = [2.0 + 1.0 * d ** -0.2 for d in tokens]
    dense_fit = fit_power_law(tokens, dense)
    moe_fit = fit_power_law(tokens, moe)
    crossover = find_crossover(dense_fit, moe_fit, min(tokens) / 10, max(tokens) * 10)
    assert crossover is not None
    assert 3e3 < crossover < 5e4
    from fit_scaling_moe import curve
    # The order must flip across the crossover.
    before = curve(dense_fit, crossover / 2) - curve(moe_fit, crossover / 2)
    after = curve(dense_fit, crossover * 2) - curve(moe_fit, crossover * 2)
    assert before * after < 0


def test_crossover_absent_when_curves_never_meet():
    tokens = [10 ** (3 + i * 0.5) for i in range(4)]
    dense = [2.0 + 12.0 * d ** -0.3 for d in tokens]
    moe = [2.0 + 10.0 * d ** -0.3 for d in tokens]      # always below dense
    dense_fit = fit_power_law(tokens, dense)
    moe_fit = fit_power_law(tokens, moe)
    assert find_crossover(dense_fit, moe_fit, min(tokens) / 10, max(tokens) * 10) is None


def test_build_corpus_three_way_split_is_disjoint(tmp_path):
    """--dev-chars/--test-chars produce a disjoint non-repeated 3-way split."""
    import subprocess
    src = tmp_path / "src"
    src.mkdir()
    lines = [
        f"Ordinary prose sentence number {i:04d} contains enough letters for filters."
        for i in range(400)
    ]
    (src / "source.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "build_corpus.py", "--source", "local", "--root", str(src),
         "--chars", "3000", "--dev-chars", "300", "--test-chars", "300",
         "--out-dir", str(out)],
        cwd=str(_PROJECT_ROOT / "step18"), capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    stats = __import__("json").loads((out / "corpus_stats.json").read_text(encoding="utf-8"))
    assert stats["split"] == "95/2.5/2.5"
    assert stats["overlap_lines"] == 0
    assert stats["train_chars"] <= 3000 and stats["dev_chars"] <= 300 and stats["test_chars"] <= 300
    assert stats["train_chars"] >= 3000 * 0.95
    assert stats["dev_chars"] >= 300 * 0.95 and stats["test_chars"] >= 300 * 0.95
    train = set((out / "train.txt").read_text(encoding="utf-8").splitlines())
    dev = set((out / "dev.txt").read_text(encoding="utf-8").splitlines())
    test = set((out / "test.txt").read_text(encoding="utf-8").splitlines())
    assert train and dev and test
    assert train.isdisjoint(dev) and train.isdisjoint(test) and dev.isdisjoint(test)
    assert not (out / "val.txt").exists()
