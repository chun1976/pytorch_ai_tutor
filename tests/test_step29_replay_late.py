#!/usr/bin/env python3
"""Step 29 (#21d): late replay schedule, verdict arithmetic and artifact verification."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_STEP29 = Path(__file__).parent.parent / "step29"
if str(_STEP29) not in sys.path:
    sys.path.insert(0, str(_STEP29))

import distill  # noqa: E402
import domain_replay_late  # noqa: E402
import verify_replay  # noqa: E402


def _blocks(value: float) -> dict[int, list[float]]:
    return {seed: [value] * 4 for seed in (42, 43, 44)}


def _make_blocks(*, domain_base=1.0, domain_kd=0.9, replay_kd=0.88,
                 general_base=1.2, g_domain_base=1.3, g_domain_kd=1.4,
                 g_replay_kd=1.15, g_general_base=1.0):
    return {
        "domain_base": {"domain_test": _blocks(domain_base),
                        "general_test": _blocks(g_domain_base)},
        "domain_kd": {"domain_test": _blocks(domain_kd),
                      "general_test": _blocks(g_domain_kd)},
        "replay_kd": {"domain_test": _blocks(replay_kd),
                      "general_test": _blocks(g_replay_kd)},
        "general_base": {"domain_test": _blocks(general_base),
                         "general_test": _blocks(g_general_base)},
    }


def test_replay_schedule_is_late_10_percent():
    steps = 1000
    general = [s for s in range(1, steps + 1) if domain_replay_late.is_replay_step(s)]
    assert len(general) == 100
    assert general[:3] == [505, 510, 515]
    assert domain_replay_late.is_replay_step(1) is False
    assert domain_replay_late.is_replay_step(500) is False
    assert domain_replay_late.is_replay_step(504) is False
    assert domain_replay_late.is_replay_step(505) is True
    assert domain_replay_late.is_replay_step(1000) is True
    assert steps - len(general) == 900


def test_summarize_replay_confirmed():
    summary = domain_replay_late.summarize_replay(_make_blocks(), {"passed": True}, rounds=100)
    assert summary["verdict"] == "confirmed"
    assert summary["benefit"]["passed"] is True
    assert summary["retention"]["passed"] is True
    assert summary["benefit"]["gap_domain"] == pytest.approx(0.4)
    assert summary["benefit"]["gap_replay"] == pytest.approx(0.15)
    assert summary["benefit"]["gap_reduction"] == pytest.approx(0.625)
    assert summary["benefit"]["delta"]["mean"] == pytest.approx(-0.25)
    assert summary["retention"]["delta"]["mean"] == pytest.approx(-0.12)


def test_summarize_replay_partial_when_domain_gain_lost():
    # retention delta 0 fails CI<0 even though benefit still holds
    summary = domain_replay_late.summarize_replay(
        _make_blocks(replay_kd=1.0), {"passed": True}, rounds=100)
    assert summary["verdict"] == "partial"
    assert summary["benefit"]["passed"] is True
    assert summary["retention"]["passed"] is False


def test_summarize_replay_refuted_when_replay_worse_on_general():
    summary = domain_replay_late.summarize_replay(
        _make_blocks(replay_kd=1.0, g_replay_kd=1.5), {"passed": True}, rounds=100)
    assert summary["verdict"] == "refuted"
    assert summary["benefit"]["passed"] is False
    assert summary["benefit"]["delta"]["mean"] > 0


def test_summarize_replay_not_confirmed_and_gate_failed():
    summary = domain_replay_late.summarize_replay(
        _make_blocks(replay_kd=1.0, g_replay_kd=1.4), {"passed": True}, rounds=100)
    assert summary["verdict"] == "not_confirmed"
    failed = domain_replay_late.summarize_replay(_make_blocks(), {"passed": False}, rounds=100)
    assert failed["verdict"] == "manipulation_failed"


def test_train_replay_student_cpu_smoke_and_dual_dev_curve():
    torch.manual_seed(0)
    config = distill.GPTConfig(d_model=32, n_heads=4, n_layers=1, n_kv_heads=2,
                               vocab_size=32, max_seq_len=32, ffn_hidden=64)
    model = distill.GPT(config)
    teacher = distill.GPT(config).eval()
    domain_ids = torch.randint(0, 32, (300,))
    general_ids = torch.randint(0, 32, (300,))
    domain_dev = torch.randint(0, 32, (1 + 2 * 8,))
    general_dev = torch.randint(0, 32, (1 + 2 * 8,))
    curve = domain_replay_late.train_replay_student(
        model, teacher, domain_ids, general_ids, steps=505, batch_size=2,
        seq_len=8, lr=1e-3, alpha=0.5, temperature=2.0, seed=42,
        device=torch.device("cpu"), domain_dev_ids=domain_dev,
        general_dev_ids=general_dev, dev_every=505, eval_batch_size=2,
    )
    assert len(curve) == 1 and curve[0]["step"] == 505
    assert curve[0]["domain_dev"]["blocks"] == 2
    assert curve[0]["general_dev"]["blocks"] == 2


@pytest.mark.skipif(
    not (_STEP29 / "results" / "domain_replay_late.json").exists(),
    reason="requires archived #21d T4 artifacts",
)
def test_archived_replay_artifacts_recompute_exactly():
    result = verify_replay.verify_package(
        _STEP29 / "results" / "domain_replay_late.json",
        _STEP29 / "results" / "domain_replay_late_blocks.npz",
        _STEP29 / "results" / "domain_replay_late_provenance.json",
    )
    assert result["ok"], result["errors"]
