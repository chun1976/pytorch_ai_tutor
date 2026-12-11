#!/usr/bin/env python3
"""Step 29 evaluation: four arms x 40 tasks, plus rollback."""
from __future__ import annotations

import random
import statistics
import time
from pathlib import Path

from arms import Agent
from task_set import build_tasks


def _bootstrap(a: list[int], b: list[int], rounds: int = 2000):
    rng = random.Random(42)
    n = len(a)
    diffs = sorted(sum(b[i] - a[i] for i in [rng.randrange(n) for _ in range(n)]) / n
                   for _ in range(rounds))
    mean = sum(b[i] - a[i] for i in range(n)) / n
    return round(mean, 3), round(diffs[int(0.025 * rounds)], 3), round(diffs[int(0.975 * rounds)], 3)


def run_arm(tasks, agent: Agent) -> list[dict]:
    rows = []
    for task in tasks:
        started = time.perf_counter()
        result = agent.answer(task)
        rows.append({"id": task["id"], "group": task["group"], "ok": int(result["ok"]),
                     "calls": result["calls"],
                     "ms": round((time.perf_counter() - started) * 1000, 2)})
    return rows


def summarise(rows: list[dict]) -> dict:
    by_group = {}
    for group in ("memory", "skill", "both"):
        subset = [r for r in rows if r["group"] == group]
        if subset:
            by_group[group] = round(sum(r["ok"] for r in subset) / len(subset), 3)
    return {"completion": round(sum(r["ok"] for r in rows) / len(rows), 3),
            "by_group": by_group,
            "calls": round(sum(r["calls"] for r in rows) / len(rows), 2),
            "p95_ms": sorted(r["ms"] for r in rows)[int(0.95 * (len(rows) - 1))]}


def evaluate(tasks, memory, skills) -> dict:
    arms = {
        "baseline": Agent(),
        "memory": Agent(memory=memory),
        "skills": Agent(skills=skills),
        "both": Agent(memory=memory, skills=skills),
    }
    results, rows = {}, {}
    for name, agent in arms.items():
        rows[name] = run_arm(tasks, agent)
        results[name] = summarise(rows[name])

    delta = _bootstrap([r["ok"] for r in rows["baseline"]], [r["ok"] for r in rows["both"]])
    cost_delta = _bootstrap([r["calls"] for r in rows["baseline"]],
                            [r["calls"] for r in rows["both"]])
    rollback = Agent()                              # skills/memory removed
    rollback_rows = run_arm(tasks, rollback)
    rollback_delta = _bootstrap([r["ok"] for r in rows["baseline"]],
                                [r["ok"] for r in rollback_rows])
    return {"arms": results, "delta_both_vs_baseline": {"mean": delta[0], "ci95": [delta[1], delta[2]]},
            "calls_delta": {"mean": cost_delta[0], "ci95": [cost_delta[1], cost_delta[2]]},
            "rollback": {"completion": round(sum(r["ok"] for r in rollback_rows) / len(rollback_rows), 3),
                         "delta_vs_baseline": {"mean": rollback_delta[0],
                                               "ci95": [rollback_delta[1], rollback_delta[2]]}},
            "rows": rows}
