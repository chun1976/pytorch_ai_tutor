#!/usr/bin/env python3
"""RQ-03: does a stored knowledge object transfer to held-out tasks?

Pre-registered in docs/research/RQ-03.md.

Two families:
  A  ((a+b)*c - d)/e   needs 4 tool calls; the baseline planner has a budget of 2
  B  a*b + c           needs 2 calls; the object's precondition does NOT match

Treatment = object when applicable, otherwise the same baseline planner.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
import time
from pathlib import Path

import sys

_STEP25 = Path(__file__).resolve().parents[1] / "step25"
if str(_STEP25) not in sys.path:
    sys.path.insert(0, str(_STEP25))

import tool_runtime  # noqa: E402
from registry import Registry, call  # noqa: E402

BUDGET = 2


def tasks_a() -> list[dict]:
    rng = random.Random(3)
    return [{"a": rng.randint(2, 9), "b": rng.randint(1, 9), "c": rng.randint(2, 5),
             "d": rng.randint(1, 5), "e": rng.randint(2, 4)} for _ in range(20)]


def tasks_b() -> list[dict]:
    rng = random.Random(4)
    return [{"a": rng.randint(2, 9), "b": rng.randint(2, 9), "c": rng.randint(1, 9)}
            for _ in range(20)]


def expected_a(t: dict) -> float:
    return ((t["a"] + t["b"]) * t["c"] - t["d"]) / t["e"]


def expected_b(t: dict) -> float:
    return t["a"] * t["b"] + t["c"]


def baseline(ops: list, budget: int = BUDGET) -> dict:
    """A planner that can afford at most `budget` tool calls."""
    value = None
    for index, op in enumerate(ops):
        if index >= budget:
            return {"ok": False, "calls": budget, "result": value}
        expression = op(value)
        response = tool_runtime.call("calc", {"expression": expression})
        if not response["ok"]:
            return {"ok": False, "calls": index + 1, "result": value}
        value = response["result"]["value"]
    return {"ok": True, "calls": len(ops), "result": value}


def ops_a(t: dict) -> list:
    return [lambda v: f'{t["a"]}+{t["b"]}',
            lambda v: f'{v}*{t["c"]}',
            lambda v: f'{v}-{t["d"]}',
            lambda v: f'{v}/{t["e"]}']


def ops_b(t: dict) -> list:
    return [lambda v: f'{t["a"]}*{t["b"]}',
            lambda v: f'{v}+{t["c"]}']


def make_object(root: Path) -> Registry:
    (root / "macro.json").write_text(json.dumps({
        "name": "deep_chain",
        "version": "1.0.0",
        "signature": {"inputs": {"a": "num", "b": "num", "c": "num", "d": "num", "e": "num"},
                      "outputs": {"value": "num"}},
        "steps": [{"tool": "calc",
                   "args": {"expression": "(({a}+{b})*{c}-{d})/{e}"}}],
        "requires": ["calc"],
    }), encoding="utf-8")
    return Registry(root)


def solve(family: str, task: dict, registry: Registry) -> dict:
    """Baseline vs treatment for one task."""
    if family == "A":
        base = baseline(ops_a(task))
        try:
            obj = registry.resolve("deep_chain", "1.0.0")
            treat = call(obj, task, tool_runtime)
            treat_ok = treat["ok"] and math.isclose(treat["output"]["value"],
                                                    expected_a(task), rel_tol=1e-6)
            treat_calls = len(treat["trace"])
        except KeyError:
            treat_ok, treat_calls = False, 0
        return {"family": family, "baseline_ok": base["ok"], "baseline_calls": base["calls"],
                "treatment_ok": bool(treat_ok), "treatment_calls": treat_calls,
                "expected": expected_a(task)}
    base = baseline(ops_b(task))
    # object precondition does not hold for family B → fall back to baseline
    return {"family": family, "baseline_ok": base["ok"], "baseline_calls": base["calls"],
            "treatment_ok": base["ok"], "treatment_calls": base["calls"],
            "expected": expected_b(task)}


def bootstrap_ci(a: list[int], b: list[int], rounds: int = 2000) -> tuple[float, float, float]:
    rng = random.Random(42)
    n = len(a)
    diffs = sorted(sum(b[i] - a[i] for i in [rng.randrange(n) for _ in range(n)]) / n
                   for _ in range(rounds))
    mean = sum(b[i] - a[i] for i in range(n)) / n
    return round(mean, 3), round(diffs[int(0.025 * rounds)], 3), round(diffs[int(0.975 * rounds)], 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "rq03.json"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        registry = make_object(Path(tmp))
        rows = [solve("A", t, registry) for t in tasks_a()]
        # control: a planner with enough budget, to separate "cannot plan" from "reuse"
        for row, task in zip(rows, tasks_a()):
            full = baseline(ops_a(task), budget=99)
            row["baseline_unbounded_ok"] = full["ok"]
            row["baseline_unbounded_calls"] = full["calls"]
        rows += [solve("B", t, registry) for t in tasks_b()]

    deep = [r for r in rows if r["family"] == "A"]
    shallow = [r for r in rows if r["family"] == "B"]
    mean, low, high = bootstrap_ci([int(r["baseline_ok"]) for r in deep],
                                   [int(r["treatment_ok"]) for r in deep])
    shallow_delta = (sum(r["treatment_ok"] for r in shallow) -
                     sum(r["baseline_ok"] for r in shallow)) / len(shallow)

    verdict = "confirmed" if low > 0 and shallow_delta >= 0 else (
        "refuted" if high < 0 else "inconclusive")
    payload = {
        "rq": "RQ-03",
        "deep": {"n": len(deep),
                 "baseline_success": round(sum(r["baseline_ok"] for r in deep) / len(deep), 3),
                 "treatment_success": round(sum(r["treatment_ok"] for r in deep) / len(deep), 3)},
        "deep_delta": {"mean": mean, "ci95": [low, high]},
        "shallow": {"n": len(shallow),
                    "baseline_success": round(sum(r["baseline_ok"] for r in shallow) / len(shallow), 3),
                    "treatment_success": round(sum(r["treatment_ok"] for r in shallow) / len(shallow), 3),
                    "delta": round(shallow_delta, 3)},
        "mean_calls": {
            "deep_baseline_budget2": round(sum(r["baseline_calls"] for r in deep) / len(deep), 2),
            "deep_baseline_budget99": round(sum(r["baseline_unbounded_calls"] for r in deep) / len(deep), 2),
            "deep_treatment": round(sum(r["treatment_calls"] for r in deep) / len(deep), 2),
        },
        "deep_unbounded_success": round(
            sum(r["baseline_unbounded_ok"] for r in deep) / len(deep), 3),
        "verdict": verdict,
        "rows": rows,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("deep", "deep_delta", "shallow",
                                              "mean_calls", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
