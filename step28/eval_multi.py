#!/usr/bin/env python3
"""Step 28 evaluation: single agent vs two-level routing on 40 tasks.

Acceptance (docs/plans/steps-28-29-spec.md):
  - completion is non-inferior (>= -5pp);
  - cost is explainable (routed should be cheaper here by construction of the task mix).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from executor import LocalExecutor
from router import Router, run_single
from trace import Trace

HERE = Path(__file__).resolve().parent


def tasks() -> list[dict]:
    rng = random.Random(7)
    out = []
    for i in range(30):
        a, b = rng.randint(3, 19), rng.randint(3, 19)
        out.append({"id": f"c{i:02d}", "kind": "calc", "expression": f"{a}*{b}",
                    "expected": a * b})
    # queries are drawn from the step25 knowledge base so every task is answerable
    kb = [("memory tool", "files"), ("compaction", "summarise"), ("sessions", "history"),
          ("adk state", "prefix"), ("a2a", "capabilities"), ("forgetting", "benchmark"),
          ("agent card", "capabilities"), ("state", "prefix"),
          ("user app temp", "prefix"), ("conversation history", "history")]
    for i, (query, keyword) in enumerate(kb):
        out.append({"id": f"k{i:02d}", "kind": "kb", "query": query,
                    "expect_keyword": keyword or ""})
    return out


def check(task: dict, result: dict) -> bool:
    if task["kind"] == "calc":
        return math.isclose(result.get("value", float("nan")), task["expected"], rel_tol=1e-9)
    text = " ".join(hit.get("text", "") for hit in result.get("hits", [])).lower()
    return bool(task["expect_keyword"]) and task["expect_keyword"].lower() in text


def bootstrap(a: list[float], b: list[float], rounds: int = 2000) -> tuple[float, float, float]:
    rng = random.Random(42)
    n = len(a)
    diffs = sorted(sum(b[i] - a[i] for i in [rng.randrange(n) for _ in range(n)]) / n
                   for _ in range(rounds))
    mean = sum(b[i] - a[i] for i in range(n)) / n
    return round(mean, 3), round(diffs[int(0.025 * rounds)], 3), round(diffs[int(0.975 * rounds)], 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "results" / "multi_agent.json"))
    parser.add_argument("--trace", default=str(HERE / "results" / "multi_agent_trace.jsonl"))
    args = parser.parse_args()

    small = LocalExecutor("small", ["calc"])
    planner = LocalExecutor("planner", ["calc", "kb"])
    router = Router(small, planner, Trace(Path(args.trace)))

    rows = []
    for task in tasks():
        base = run_single(planner, task)
        routed = router.run(task)
        rows.append({
            "id": task["id"], "kind": task["kind"],
            "baseline_ok": bool(base["ok"] and check(task, base["result"])),
            "routed_ok": bool(routed["ok"] and check(task, routed["result"])),
            "baseline_cost": base["usage"]["cost"], "routed_cost": routed["usage"]["cost"],
            "escalated": routed["usage"]["escalated"],
            "ms": routed["ms"],
        })

    base_ok = [int(r["baseline_ok"]) for r in rows]
    routed_ok = [int(r["routed_ok"]) for r in rows]
    base_cost = [r["baseline_cost"] for r in rows]
    routed_cost = [r["routed_cost"] for r in rows]
    comp_delta = bootstrap(base_ok, routed_ok)
    cost_delta = bootstrap(base_cost, routed_cost)
    p95 = sorted(r["ms"] for r in rows)[int(0.95 * (len(rows) - 1))]

    payload = {
        "tasks": len(rows),
        "baseline_completion": round(sum(base_ok) / len(rows), 3),
        "routed_completion": round(sum(routed_ok) / len(rows), 3),
        "completion_delta": {"mean": comp_delta[0], "ci95": [comp_delta[1], comp_delta[2]]},
        "baseline_cost": round(sum(base_cost) / len(rows), 2),
        "routed_cost": round(sum(routed_cost) / len(rows), 2),
        "cost_delta": {"mean": cost_delta[0], "ci95": [cost_delta[1], cost_delta[2]]},
        "escalation_rate": round(sum(r["escalated"] for r in rows) / len(rows), 3),
        "p95_ms": round(p95, 2),
        "non_inferior": comp_delta[1] >= -0.05,
        "cost_explained": cost_delta[0] < 0,
        "rows": rows,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("tasks", "baseline_completion", "routed_completion",
                                              "completion_delta", "baseline_cost", "routed_cost",
                                              "cost_delta", "escalation_rate", "non_inferior",
                                              "cost_explained")}, indent=2))


if __name__ == "__main__":
    main()
