#!/usr/bin/env python3
"""E2 retest v2: statistics helpers and block-eval/training smoke."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_STEP29 = Path(__file__).parent.parent / "step29"
if str(_STEP29) not in sys.path:
    sys.path.insert(0, str(_STEP29))

import e2_retest_v2 as v2  # noqa: E402
from distill import GPT, GPTConfig  # noqa: E402


def _tiny_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(GPTConfig(d_model=32, n_heads=4, n_layers=1, n_kv_heads=2,
                         vocab_size=32, max_seq_len=32, ffn_hidden=64))


def test_paired_bootstrap_constant_deltas():
    mean, low, high = v2.paired_bootstrap([-0.5, -0.5, -0.5], rounds=100)
    assert mean == low == high == -0.5


def test_gate_metrics_pass_and_fail():
    base = {42: [1.0, 1.0, 1.0, 1.0], 43: [1.2, 1.2, 1.2, 1.2]}
    passed = v2.gate_metrics([0.9, 0.9, 0.9, 0.9], base, rounds=100)
    assert passed["passed"] is True
    failed = v2.gate_metrics([1.3, 1.3, 1.3, 1.3], base, rounds=100)
    assert failed["passed"] is False


def test_final_metrics_verdict_and_seed_consistency():
    base = {s: [1.0] * 8 for s in (42, 43, 44)}
    dist = {s: [0.9] * 8 for s in (42, 43, 44)}
    confirmed = v2.final_metrics(base, dist, rounds=100)
    assert confirmed["verdict"] == "confirmed"
    assert confirmed["all_seeds_better"] is True
    assert confirmed["mean_seed_delta_ce_minus_base"]["ci95"][1] < 0

    worse = v2.final_metrics(base, {s: [1.1] * 8 for s in (42, 43, 44)}, rounds=100)
    assert worse["verdict"] == "refuted"

    mixed = v2.final_metrics(
        base, {42: [0.8] * 8, 43: [0.8] * 8, 44: [1.1] * 8}, rounds=100)
    # pooled mean is negative with a tight CI, but one seed is worse -> not confirmed
    assert mixed["mean_seed_delta_ce_minus_base"]["mean"] == -0.1
    assert mixed["all_seeds_better"] is False
    assert mixed["verdict"] == "inconclusive"


def test_eval_blocks_matches_manual_per_block_ce():
    model = _tiny_model(0)
    ids = torch.randint(0, 32, (1 + 3 * 8,))
    got = v2.eval_blocks(model, ids, seq_len=8, batch_size=2, device=torch.device("cpu"))
    assert len(got) == 3
    manual = []
    with torch.no_grad():
        for i in range(3):
            chunk = ids[i * 8:i * 8 + 9].unsqueeze(0)
            logits = model(chunk)["logits"][:, :-1, :]
            loss = F.cross_entropy(logits.reshape(-1, 32),
                                   chunk[:, 1:].reshape(-1)).item()
            manual.append(loss)
    assert all(abs(a - b) < 1e-5 for a, b in zip(got, manual))


def test_train_student_baseline_and_distill_cpu_smoke():
    torch.manual_seed(0)
    train_ids = torch.randint(0, 32, (300,))
    dev_ids = torch.randint(0, 32, (1 + 2 * 8,))
    base = _tiny_model(1)
    curve = v2.train_student(
        base, None, train_ids, steps=2, batch_size=2, seq_len=8, lr=1e-3,
        alpha=1.0, temperature=2.0, seed=42, device=torch.device("cpu"),
        dev_ids=dev_ids, dev_every=2, eval_batch_size=2,
    )
    assert len(curve) == 1 and curve[0]["step"] == 2 and curve[0]["blocks"] == 2
    model = _tiny_model(1)
    teacher = _tiny_model(7)
    curve2 = v2.train_student(
        model, teacher, train_ids, steps=2, batch_size=2, seq_len=8, lr=1e-3,
        alpha=0.5, temperature=2.0, seed=42, device=torch.device("cpu"),
        dev_ids=None, dev_every=2,
    )
    assert curve2 == []
