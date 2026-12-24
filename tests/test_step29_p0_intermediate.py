#!/usr/bin/env python3
"""Step 29 (P0-followup): intermediate checkpoint Pareto analysis tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_STEP29 = Path(__file__).parent.parent / "step29"
if str(_STEP29) not in sys.path:
    sys.path.insert(0, str(_STEP29))

import distill  # noqa: E402
import domain_replay_p0 as p0  # noqa: E402
import verify_p0_intermediate  # noqa: E402


def test_schedule_counts_for_three_frozen_configs():
    assert p0.is_replay_step(1, "uniform20") is False
    assert p0.is_replay_step(5, "uniform20") is True
    c20 = p0.schedule_counts(1000, "uniform20")
    assert c20["general_batches"] == 200 and c20["domain_batches"] == 800
    assert p0.is_replay_step(9, "uniform10") is False
    assert p0.is_replay_step(10, "uniform10") is True
    c10 = p0.schedule_counts(1000, "uniform10")
    assert c10["general_batches"] == 100 and c10["domain_batches"] == 900
    assert p0.is_replay_step(500, "late10") is False
    assert p0.is_replay_step(505, "late10") is True
    cl = p0.schedule_counts(1000, "late10")
    assert cl["general_batches"] == 100 and cl["domain_batches"] == 900
    assert p0.is_replay_step(501, "late10") is False


def _b(value: float) -> dict[int, list[float]]:
    return {seed: [value] * 4 for seed in (42, 43, 44)}


def _base_blocks():
    return {
        "domain_base": {"domain_test": _b(1.0), "general_test": _b(1.3)},
        "domain_kd": {"domain_test": _b(0.9), "general_test": _b(1.4)},
        "general_base": {"domain_test": _b(1.2), "general_test": _b(1.0)},
    }


def _p0_case(intermediate_domain: float, intermediate_general: float,
             final_domain: float, final_general: float):
    baselines = {cfg: _base_blocks() for cfg in p0.CONFIG_KEYS}
    p0_blocks = {}
    archived_final = {}
    for cfg in p0.CONFIG_KEYS:
        final_d = _b(final_domain)
        final_g = _b(final_general)
        p0_blocks[cfg] = {
            200: {"domain_test": _b(intermediate_domain),
                  "general_test": _b(intermediate_general)},
            1000: {"domain_test": final_d, "general_test": final_g},
        }
        archived_final[cfg] = {"domain_test": final_d, "general_test": final_g}
    gates = {cfg: {"passed": True} for cfg in p0.CONFIG_KEYS}
    repro = {"passed": True, "threshold": p0.REPRO_TOL,
             "max_abs_diff": 0.0, "max_mean_ce_delta": 0.0}
    return p0_blocks, baselines, archived_final, gates, repro


def test_summarize_p0_dominance_and_dual_threshold():
    args = _p0_case(intermediate_domain=0.88, intermediate_general=1.15,
                    final_domain=0.94, final_general=1.25)
    out = p0.summarize_p0(*args, steps=[200, 1000], rounds=100)
    assert out["hypotheses"]["H_P0a"] is True
    assert out["hypotheses"]["H_P0b"] is True
    assert out["verdict"] == "confirmed"
    cfg = out["configs"]["uniform20"]
    assert cfg["metrics_by_step"]["200"]["benefit"]["passed"] is True
    assert cfg["metrics_by_step"]["200"]["retention"]["passed"] is True
    assert cfg["metrics_by_step"]["1000"]["benefit"]["passed"] is False
    assert cfg["metrics_by_step"]["1000"]["retention"]["passed"] is False


def test_summarize_p0_dual_threshold_without_dominance():
    # final benefit passes (1.1) but retention fails (0.94); intermediate
    # improves domain to 0.88 but general worsens to 1.15 -> dual passes, no dominance.
    args = _p0_case(intermediate_domain=0.88, intermediate_general=1.15,
                    final_domain=0.94, final_general=1.10)
    out = p0.summarize_p0(*args, steps=[200, 1000], rounds=100)
    assert out["hypotheses"]["H_P0a"] is False
    assert out["hypotheses"]["H_P0b"] is True
    assert out["verdict"] == "confirmed"


def test_summarize_p0_partial_one_axis_and_not_confirmed():
    args = _p0_case(intermediate_domain=0.95, intermediate_general=1.15,
                    final_domain=0.94, final_general=1.25)
    out = p0.summarize_p0(*args, steps=[200, 1000], rounds=100)
    assert out["hypotheses"] == {"H_P0a": False, "H_P0b": False}
    assert out["verdict"] == "partial"
    args2 = _p0_case(intermediate_domain=0.95, intermediate_general=1.30,
                     final_domain=0.94, final_general=1.25)
    out2 = p0.summarize_p0(*args2, steps=[200, 1000], rounds=100)
    assert out2["verdict"] == "not_confirmed"


def test_summarize_p0_failure_verdicts():
    args = list(_p0_case(0.88, 1.15, 0.94, 1.25))
    args[4] = {"passed": False, "threshold": p0.REPRO_TOL,
               "max_abs_diff": 0.01, "max_mean_ce_delta": 0.01}
    out = p0.summarize_p0(*args, steps=[200, 1000], rounds=100)
    assert out["verdict"] == "reproduction_failed"
    args_gate = list(_p0_case(0.88, 1.15, 0.94, 1.25))
    args_gate[3] = {cfg: {"passed": cfg != "late10"} for cfg in p0.CONFIG_KEYS}
    out_gate = p0.summarize_p0(*args_gate, steps=[200, 1000], rounds=100)
    assert out_gate["verdict"] == "manipulation_failed"


def test_train_replay_p0_cpu_smoke_saves_checkpoints_and_dev():
    torch.manual_seed(0)
    cfg = distill.GPTConfig(d_model=32, n_heads=4, n_layers=1, n_kv_heads=2,
                            vocab_size=32, max_seq_len=32, ffn_hidden=64)
    model = distill.GPT(cfg)
    teacher = distill.GPT(cfg).eval()
    domain_ids = torch.randint(0, 32, (300,))
    general_ids = torch.randint(0, 32, (300,))
    d_dev = torch.randint(0, 32, (1 + 2 * 8,))
    g_dev = torch.randint(0, 32, (1 + 2 * 8,))
    curve, saved = p0.train_replay_p0(
        model, teacher, domain_ids, general_ids, config="uniform20",
        steps=4, checkpoint_steps=[2, 4], batch_size=2, seq_len=8,
        lr=1e-3, alpha=0.5, temperature=2.0, seed=42,
        device=torch.device("cpu"), domain_dev_ids=d_dev,
        general_dev_ids=g_dev, eval_batch_size=2,
    )
    assert [c["step"] for c in curve] == [2, 4]
    assert curve[0]["domain_dev"]["blocks"] == 2
    assert curve[0]["general_dev"]["blocks"] == 2
    assert saved == {}


def test_train_replay_p0_checkpoint_files(tmp_path):
    torch.manual_seed(0)
    cfg = distill.GPTConfig(d_model=32, n_heads=4, n_layers=1, n_kv_heads=2,
                            vocab_size=32, max_seq_len=32, ffn_hidden=64)
    model = distill.GPT(cfg)
    teacher = distill.GPT(cfg).eval()
    domain_ids = torch.randint(0, 32, (300,))
    general_ids = torch.randint(0, 32, (300,))
    d_dev = torch.randint(0, 32, (1 + 2 * 8,))
    g_dev = torch.randint(0, 32, (1 + 2 * 8,))
    curve, saved = p0.train_replay_p0(
        model, teacher, domain_ids, general_ids, config="late10",
        steps=4, checkpoint_steps=[2, 4], batch_size=2, seq_len=8,
        lr=1e-3, alpha=0.5, temperature=2.0, seed=43,
        device=torch.device("cpu"), domain_dev_ids=d_dev,
        general_dev_ids=g_dev, eval_batch_size=2, checkpoint_root=tmp_path,
    )
    assert set(saved) == {2, 4}
    for step in (2, 4):
        path = tmp_path / "late10" / "seed43" / f"step{step}.pt"
        assert path.exists()
        reloaded = p0._load_student_checkpoint(path, torch.device("cpu"))
        assert reloaded.config.vocab_size == 32


def test_kernel_has_os_and_frozen_teacher_table():
    src = (_STEP29 / "domain_replay_p0_kernel.py").read_text(encoding="utf-8")
    compile(src, "domain_replay_p0_kernel.py", "exec")
    assert "import os" in src
    assert "p0_teachers" in src
    assert "verify_p0_intermediate.py" in src
    for cfg in p0.CONFIG_KEYS:
        assert p0.CONFIGS[cfg]["teacher_sha"] in src


@pytest.mark.skipif(
    not (_STEP29 / "results" / "p0_intermediate.json").exists(),
    reason="requires archived P0-followup GPU artifacts",
)
def test_archived_p0_intermediate_recompute_exactly():
    out = verify_p0_intermediate.verify_package(
        _STEP29 / "results" / "p0_intermediate.json",
        _STEP29 / "results" / "p0_intermediate_blocks.npz",
        _STEP29 / "results",
        _STEP29 / "results" / "p0_intermediate_provenance.json",
    )
    assert out["ok"], out["errors"]
