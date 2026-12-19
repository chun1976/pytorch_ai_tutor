#!/usr/bin/env python3
"""Step 27 (#23): online update registry, bounded synthesis and eval gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parent.parent
for folder in ("step25", "step27"):
    path = str(_ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)

import eval_online  # noqa: E402
import tool_runtime  # noqa: E402
from online_update import (  # noqa: E402
    OnlineUpdateRegistry,
    _eval_placeholder,
    build_object_payload,
    gate_decision,
    induce_candidate,
    score_object,
)


@pytest.fixture(autouse=True)
def _clear_tool_cache():
    tool_runtime._CACHE.clear()
    yield
    tool_runtime._CACHE.clear()


def test_induce_candidate_from_feedback_round1_and_round2():
    r1 = induce_candidate(eval_online.FEEDBACK_ROUND1)
    assert r1["ok"] is True and r1["matches"] >= 1
    assert _eval_placeholder(r1["expression"], {"a": 7, "b": 8, "c": 9}) == 135

    r2 = induce_candidate(eval_online.FEEDBACK_ROUND2)
    assert r2["ok"] is True and r2["matches"] >= 1
    assert _eval_placeholder(r2["expression"], {"a": 7, "b": 8, "c": 9}) == 47

    impossible = induce_candidate(
        [{"inputs": {"a": 1, "b": 2, "c": 3}, "expected": 999999}])
    assert impossible == {"ok": False, "reason": "no_candidate", "matches": 0}


def test_gate_accepts_improvement_with_zero_guard_regressions():
    gate = gate_decision([0] * 40, [1] * 40, [1] * 12, [1] * 12, rounds=100)
    assert gate["accepted"] is True
    assert gate["reason"] == "accepted"
    assert gate["eval"]["delta"]["ci95"][0] > 0
    assert gate["guard"]["regressions"] == 0


def test_gate_rejects_regression_even_with_improvement():
    gate = gate_decision([0] * 40, [1] * 40, [1] * 12, [0] * 12, rounds=100)
    assert gate["accepted"] is False
    assert gate["reason"] == "regression"
    assert gate["guard"]["regressions"] == 12


def test_gate_rejects_no_significant_gain():
    gate = gate_decision([1] * 40, [1] * 40, [1] * 12, [1] * 12, rounds=100)
    assert gate["accepted"] is False
    assert gate["reason"] == "no_significant_gain"


def test_score_object_and_verifier_work():
    root = Path("/tmp/opencode/test_step27_online_score")
    if root.exists():
        import shutil
        shutil.rmtree(root)
    reg = OnlineUpdateRegistry(root)
    reg.register(build_object_payload("score_formula", "1.0.0", "({a}*{b})+{c}"),
                 initial=True)
    obj = reg.load_object("score_formula", "1.0.0")
    rows = score_object(obj, [{"id": "x", "inputs": {"a": 2, "b": 3, "c": 4},
                               "expected": 10}], tool_runtime)
    assert rows[0]["ok"] == 1


def test_registry_promote_reject_rollback_and_replay(tmp_path):
    root = tmp_path / "online"
    reg = OnlineUpdateRegistry(root)
    reg.register(build_object_payload("demo", "1.0.0", "({a}*{b})+{c}"),
                 initial=True)
    assert reg.current_version("demo") == "1.0.0"

    reg.register(build_object_payload("demo", "1.1.0", "({a}+{b})*{c}"))
    promote = reg.record_gate(
        "demo", "1.1.0",
        gate_decision([0] * 8, [1] * 8, [1] * 4, [1] * 4, rounds=100))
    assert promote["accepted"] is True
    assert reg.current_version("demo") == "1.1.0"

    reg.register(build_object_payload("demo", "1.2.0", "({a}*{b})-{c}"))
    reject = reg.record_gate(
        "demo", "1.2.0",
        gate_decision([1] * 8, [0] * 8, [1] * 4, [0] * 4, rounds=100))
    assert reject["accepted"] is False and reject["reason"] == "regression"
    assert reg.current_version("demo") == "1.1.0"
    assert reg.state["versions"]["demo"]["1.2.0"]["status"] == "rejected"

    failed_rollback = pytest.raises(ValueError)
    with failed_rollback:
        reg.rollback("demo", "1.2.0")              # never promoted

    first = reg.rollback("demo", "1.0.0")
    assert first["changed"] is True and first["current"] == "1.0.0"
    events_before = reg.event_count
    second = reg.rollback("demo", "1.0.0")
    assert second["changed"] is False and reg.event_count == events_before

    replayed = OnlineUpdateRegistry(root)
    assert replayed.state == reg.state
    assert replayed.current_version("demo") == "1.0.0"

    # state.json is only a materialized cache: deleting it must still replay.
    (root / "state.json").unlink()
    replayed2 = OnlineUpdateRegistry(root)
    assert replayed2.state == reg.state
    assert json.loads((root / "state.json").read_text()) == reg.state
