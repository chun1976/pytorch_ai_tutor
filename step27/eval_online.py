#!/usr/bin/env python3
"""#23 online learning experiment: feedback -> candidate -> gate -> rollback.

Pre-registered in docs/research/online-learning.md; run once, do not tune.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in (ROOT / "step25", HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import tool_runtime  # noqa: E402
from online_update import (  # noqa: E402
    OnlineUpdateRegistry,
    build_object_payload,
    gate_decision,
    induce_candidate,
    score_object,
)

NAME = "score_formula"
WORK = Path("/tmp/opencode/online_learning")
RESULT = HERE / "results" / "online.json"

# Fixed feedback rows (pre-registered in docs/research/online-learning.md).
FEEDBACK_ROUND1 = [
    {"inputs": {"a": 2, "b": 3, "c": 4}, "expected": 20},   # (a+b)*c
    {"inputs": {"a": 4, "b": 5, "c": 2}, "expected": 18},
    {"inputs": {"a": 3, "b": 2, "c": 5}, "expected": 25},
    {"inputs": {"a": 5, "b": 4, "c": 3}, "expected": 27},
]
FEEDBACK_ROUND2 = [
    {"inputs": {"a": 2, "b": 3, "c": 2}, "expected": 4},    # a*b-c
    {"inputs": {"a": 4, "b": 5, "c": 3}, "expected": 17},
    {"inputs": {"a": 3, "b": 4, "c": 2}, "expected": 10},
    {"inputs": {"a": 5, "b": 2, "c": 4}, "expected": 6},
]


def heldout_tasks() -> list[dict]:
    tasks: list[dict] = []
    i = 0
    while len(tasks) < 40:
        a = 2 + (i % 5)
        b = 2 + ((3 * i) % 7)
        c = 2 + ((5 * i) % 5)
        expected = (a + b) * c
        if a * b + c != expected:        # skip inputs where old/new agree
            tasks.append({"id": f"eval-{len(tasks):02d}",
                          "inputs": {"a": a, "b": b, "c": c},
                          "expected": expected})
        i += 1
    return tasks


def guard_tasks() -> list[dict]:
    return [
        {"id": f"guard-{b - 1:02d}",
         "inputs": {"a": 1, "b": b, "c": 1}, "expected": b + 1}
        for b in range(2, 14)
    ]


def _evaluate_pair(current_obj, candidate_obj, eval_tasks, guard_tasks,
                   runtime) -> tuple[dict, dict, dict]:
    base_eval = score_object(current_obj, eval_tasks, runtime)
    cand_eval = score_object(candidate_obj, eval_tasks, runtime)
    base_guard = score_object(current_obj, guard_tasks, runtime)
    cand_guard = score_object(candidate_obj, guard_tasks, runtime)
    gate = gate_decision(base_eval, cand_eval, base_guard, cand_guard)
    return gate, {"base": base_eval, "candidate": cand_eval}, \
        {"base": base_guard, "candidate": cand_guard}


def main() -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    result_path = RESULT
    result_path.parent.mkdir(parents=True, exist_ok=True)

    registry = OnlineUpdateRegistry(WORK)
    initial_payload = build_object_payload(NAME, "1.0.0", "({a}*{b})+{c}")
    registry.register(initial_payload, initial=True)
    initial_obj = registry.load_object(NAME, "1.0.0")
    eval_tasks = heldout_tasks()
    guard_tasks_ = guard_tasks()
    runtime = tool_runtime

    # ---- Round 1: feedback -> v1.1.0 -> gate ---------------------------
    induced1 = induce_candidate(FEEDBACK_ROUND1)
    if not induced1["ok"]:
        payload = {"experiment": "#23-online-learning", "verdict": "failed",
                   "round1": {"induced": induced1, "reason": "no_candidate"},
                   "final_current": registry.current_version(NAME)}
        result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    payload1 = build_object_payload(NAME, "1.1.0", induced1["expression"])
    registry.register(payload1)
    obj1 = registry.load_object(NAME, "1.1.0")
    gate1, rows1, guard_rows1 = _evaluate_pair(
        initial_obj, obj1, eval_tasks, guard_tasks_, runtime)
    decision1 = registry.record_gate(NAME, "1.1.0", gate1)
    round1 = {
        "candidate_version": "1.1.0",
        "induced": induced1,
        "gate": gate1,
        "decision": decision1,
        "current_after": registry.current_version(NAME),
    }
    if not decision1["accepted"]:
        result = {"experiment": "#23-online-learning", "verdict": "failed",
                  "round1": round1, "final_current": registry.current_version(NAME),
                  "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    # ---- Round 2: bad feedback -> v1.2.0 -> rejected --------------------
    current_obj = registry.load_object(NAME, "1.1.0")
    induced2 = induce_candidate(FEEDBACK_ROUND2)
    if not induced2["ok"]:
        round2 = {"induced": induced2, "reason": "no_candidate",
                  "current_after": registry.current_version(NAME)}
    else:
        payload2 = build_object_payload(NAME, "1.2.0", induced2["expression"])
        registry.register(payload2)
        obj2 = registry.load_object(NAME, "1.2.0")
        gate2, rows2, guard_rows2 = _evaluate_pair(
            current_obj, obj2, eval_tasks, guard_tasks_, runtime)
        decision2 = registry.record_gate(NAME, "1.2.0", gate2)
        round2 = {
            "candidate_version": "1.2.0",
            "induced": induced2,
            "gate": gate2,
            "decision": decision2,
            "current_after": registry.current_version(NAME),
        }

    # ---- Round 3: rollback v1.1.0 -> v1.0.0 + replay -------------------
    rb1 = registry.rollback(NAME, "1.0.0")
    events_after_rb = registry.event_count
    rb2 = registry.rollback(NAME, "1.0.0")           # idempotent no-op
    replayed = OnlineUpdateRegistry(WORK)
    replay_consistent = (
        replayed.current_version(NAME) == registry.current_version(NAME)
        and replayed.state == registry.state
        and replayed.event_count == registry.event_count
    )
    round3 = {
        "rollback": rb1,
        "idempotent_rollback": rb2,
        "idempotent_no_new_event": registry.event_count == events_after_rb,
        "replay_consistent": replay_consistent,
        "events": registry.event_count,
    }
    checks = {
        "round1_promoted": decision1["accepted"] is True,
        "round2_rejected": bool(round2.get("decision", {}).get("accepted") is False),
        "round2_reason_regression": round2.get("gate", {}).get("reason") == "regression",
        "rollback_changed": rb1["changed"] is True and rb1["current"] == "1.0.0",
        "rollback_idempotent": rb2["changed"] is False and
                               round3["idempotent_no_new_event"] is True,
        "replay_consistent": replay_consistent,
    }
    final_current = registry.current_version(NAME)
    result = {
        "experiment": "#23-online-learning",
        "verdict": "confirmed" if all(checks.values()) else "failed",
        "checks": checks,
        "initial_current": "1.0.0",
        "final_current": final_current,
        "heldout_tasks": len(eval_tasks),
        "guard_tasks": len(guard_tasks_),
        "round1": round1,
        "round2": round2,
        "round3": round3,
        "event_types": [event["type"] for event in registry.events()],
        "mutated_model_weights": False,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
