#!/usr/bin/env python3
"""Step 28: card, protocol, budget, routing and the HTTP peer surface."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

_STEP28 = Path(__file__).parent.parent / "step28"
if str(_STEP28) not in sys.path:
    sys.path.insert(0, str(_STEP28))

from agent_card import AgentCard  # noqa: E402
from budget import Budget, BudgetExceeded  # noqa: E402
from executor import ExecutorError, LocalExecutor  # noqa: E402
from protocol import TaskStore  # noqa: E402
from router import Router, run_single  # noqa: E402


def test_card_validation():
    with pytest.raises(ValueError):
        AgentCard.from_dict({"name": "x"})
    with pytest.raises(ValueError):
        AgentCard.from_dict({"name": "x", "capabilities": [], "endpoints": {"tasks": "/t"},
                             "input_schema": {}})
    with pytest.raises(ValueError):
        AgentCard.from_dict({"name": "x", "capabilities": ["calc"], "endpoints": {},
                             "input_schema": {}})
    card = AgentCard.from_dict({"name": "x", "capabilities": ["calc"],
                                "endpoints": {"tasks": "/t"}, "input_schema": {}})
    assert card.supports("calc") and not card.supports("kb")


def test_protocol_terminal_states_are_immutable():
    store = TaskStore()
    task = store.create("hi")
    store.transition(task.id, "working")
    store.transition(task.id, "completed", result={"ok": True})
    store.transition(task.id, "failed", error={"code": "internal"})
    assert store.get(task.id).state == "completed"


def test_cancel_is_cooperative():
    store = TaskStore()
    task = store.create("hi")
    assert store.cancel(task.id) is True
    assert store.get(task.id).state == "canceled"
    assert store.should_stop(task.id) is True
    assert store.cancel(task.id) is False          # already terminal


def test_budget_stops_on_calls():
    budget = Budget(calls=1)
    budget.spend()
    with pytest.raises(BudgetExceeded):
        budget.spend()


def test_router_escalates_once_for_missing_capability():
    small = LocalExecutor("small", ["calc"])
    planner = LocalExecutor("planner", ["calc", "kb"])
    router = Router(small, planner)
    routed = router.run({"kind": "kb", "query": "memory tool"})
    assert routed["ok"] is True
    assert routed["usage"]["escalated"] is True
    assert routed["usage"]["cost"] == 4            # 1 small + 3 planner

    direct = router.run({"kind": "calc", "expression": "2+3"})
    assert direct["usage"]["cost"] == 1
    assert direct["usage"]["escalated"] is False


def test_router_does_not_loop_on_hard_errors(monkeypatch):
    small = LocalExecutor("small", ["calc"])
    planner = LocalExecutor("planner", ["calc", "kb"])

    def broken(payload):
        raise ExecutorError("invalid_arguments", "bad input")

    monkeypatch.setattr(small, "run", broken)
    routed = Router(small, planner).run({"kind": "calc", "expression": "2+3"})
    assert routed["ok"] is False
    assert routed["error"]["code"] == "invalid_arguments"
    assert routed["usage"]["escalated"] is False   # no retry on a non-transient error


def test_baseline_always_uses_planner():
    planner = LocalExecutor("planner", ["calc", "kb"])
    result = run_single(planner, {"kind": "calc", "expression": "6*7"})
    assert result["ok"] and result["result"]["value"] == 42
    assert result["usage"]["cost"] == 3


def test_http_peer_surface():
    from fastapi.testclient import TestClient
    from serve import create_app

    client = TestClient(create_app("small", ["calc"]))
    card = client.get("/agent.json").json()
    assert card["name"] == "small" and card["capabilities"] == ["calc"]

    created = client.post("/tasks", json={"prompt": "calc", "payload": {"kind": "calc",
                                                                        "expression": "2+2"}}).json()
    for _ in range(50):
        state = client.get(f"/tasks/{created['id']}").json()
        if state["state"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert state["state"] == "completed"
    assert state["result"]["value"] == 4
