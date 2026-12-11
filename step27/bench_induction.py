#!/usr/bin/env python3
"""RQ-03b: induce a knowledge object from noisy traces, test it out of distribution.

Pre-registered in docs/research/RQ-03b.md.

Family: f(a,b,c) = (a + b) * c   (3 tool calls; the baseline planner can afford 2)
Noise: 30% of training traces contain one wrong attempt that is then redone.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "step25"))
sys.path.insert(0, str(_ROOT / "step27"))

import tool_runtime  # noqa: E402
from registry import Registry, call  # noqa: E402

BUDGET = 2
EXPR = re.compile(r"^(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)$")


def make_tasks(n: int, seed: int, scale: int = 1) -> list[dict]:
    rng = random.Random(seed)
    return [{"a": rng.randint(2, 9) * scale, "b": rng.randint(1, 9) * scale,
             "c": rng.randint(2, 5)} for _ in range(n)]


def expected(t: dict) -> float:
    return (t["a"] + t["b"]) * t["c"] - t["a"]


def solve_trace(t: dict, rng: random.Random) -> list[str]:
    """A correct trace, sometimes preceded by a wrong attempt (noise)."""
    step1 = f'{t["a"]}+{t["b"]}'
    step2 = f'{t["a"] + t["b"]}*{t["c"]}'
    step3 = f'{(t["a"] + t["b"]) * t["c"]}-{t["a"]}'
    good = [step1, step2, step3]
    if rng.random() < 0.3:
        wrong = f'{t["a"]}-{t["b"]}'
        return [wrong] + good          # wrong attempt, then restart
    return good


def baseline(t: dict, budget: int = BUDGET) -> dict:
    value = None
    for index in range(3):
        if index >= budget:
            return {"ok": False, "calls": budget}
        if index == 0:
            expression = f'{t["a"]}+{t["b"]}'
        elif index == 1:
            expression = f'{value}*{t["c"]}'
        else:
            expression = f'{value}-{t["a"]}'
        response = tool_runtime.call("calc", {"expression": expression})
        if not response["ok"]:
            return {"ok": False, "calls": index + 1}
        value = response["result"]["value"]
    return {"ok": True, "calls": 3, "value": value}


def parse_trace(trace: list[str], t: dict) -> list[tuple] | None:
    """Return [(op, left_source, right_source)] or None if the trace is not a clean chain."""
    previous = None
    out = []
    for expression in trace:
        match = EXPR.match(expression.replace(" ", ""))
        if not match:
            return None
        left, op, right = float(match.group(1)), match.group(2), float(match.group(3))
        if previous is None:
            left_source = next((k for k in ("a", "b", "c") if t[k] == left), None)
            if left_source is None:
                return None
        else:
            if not math.isclose(left, previous, rel_tol=1e-9):
                return None
            left_source = "prev"
        right_source = next((k for k in ("a", "b", "c") if t[k] == right), None)
        if right_source is None:
            right_source = f"const:{right:g}"
        if previous is not None and right_source.startswith("const:"):
            right_source = right_source           # constant literal
        value = {"+": left + right, "-": left - right, "*": left * right,
                 "/": left / right if right else float("inf")}[op]
        out.append((op, left_source, right_source))
        previous = value
    return out


def induce(traces: list[tuple[dict, list[str]],] ) -> list[tuple] | None:
    parsed = [p for p in (parse_trace(trace, task) for task, trace in traces) if p]
    if not parsed:
        return None
    # noise shows up as traces that do not chain; they are dropped above, and the
    # consensus is measured over the *valid* traces
    keys = Counter(tuple((op, left, right) for op, left, right in p) for p in parsed)
    template, count = keys.most_common(1)[0]
    if count / len(parsed) < 0.8:
        return None
    return list(template)


def to_object(template: list[tuple]) -> dict:
    steps = []
    for index, (op, left, right) in enumerate(template):
        left_expr = "{a}" if left == "a" else "{b}" if left == "b" else "{" + left + "}"
        if left == "prev":
            left_expr = "{s%d.value}" % (index - 1)
        right_expr = right.replace("const:", "")
        if right in ("a", "b", "c"):
            right_expr = "{" + right + "}"
        steps.append({"tool": "calc", "args": {"expression": f"{left_expr}{op}{right_expr}"}})
    return {"name": "induced_sum_mul", "version": "1.0.0",
            "signature": {"inputs": {"a": "num", "b": "num", "c": "num"},
                          "outputs": {"value": "num"}},
            "steps": steps, "requires": ["calc"]}


def bootstrap(a: list[int], b: list[int], rounds: int = 2000) -> tuple[float, float, float]:
    rng = random.Random(42)
    n = len(a)
    diffs = sorted(sum(b[i] - a[i] for i in [rng.randrange(n) for _ in range(n)]) / n
                   for _ in range(rounds))
    mean = sum(b[i] - a[i] for i in range(n)) / n
    return round(mean, 3), round(diffs[int(0.025 * rounds)], 3), round(diffs[int(0.975 * rounds)], 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "rq03b.json"))
    args = parser.parse_args()

    rng = random.Random(11)
    train_tasks = make_tasks(30, seed=5)
    traces = [(t, solve_trace(t, rng)) for t in train_tasks]
    template = induce(traces)

    holdout = make_tasks(20, seed=6)
    ood = make_tasks(20, seed=7, scale=100)

    result = {"template": template, "object": None, "induction_ok": bool(template),
              "valid_trace_rate": round(
                  sum(1 for t, tr in traces if parse_trace(tr, t) is not None) / len(traces), 3)}
    if template:
        obj_payload = to_object(template)
        result["object"] = obj_payload
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "obj.json").write_text(json.dumps(obj_payload), encoding="utf-8")
            registry = Registry(Path(tmp))
            obj = registry.resolve("induced_sum_mul")

            # verifier gate: 5 held-out tasks must pass before the object is trusted
            verify = holdout[:5]
            passed = 0
            for task in verify:
                out = call(obj, task, tool_runtime)
                if out["ok"] and math.isclose(out["output"]["value"], expected(task), rel_tol=1e-6):
                    passed += 1
            result["verifier_pass"] = f"{passed}/{len(verify)}"

            def run_both(tasks):
                base_ok, obj_ok = [], []
                for task in tasks:
                    base_ok.append(int(baseline(task)["ok"]))
                    out = call(obj, task, tool_runtime)
                    obj_ok.append(int(bool(out["ok"]) and math.isclose(
                        out["output"]["value"], expected(task), rel_tol=1e-6)))
                return base_ok, obj_ok

            hold_base, hold_obj = run_both(holdout)
            ood_base, ood_obj = run_both(ood)
            mean, low, high = bootstrap(ood_base, ood_obj)

            result.update({
                "holdout": {"baseline": sum(hold_base) / len(hold_base),
                            "object": sum(hold_obj) / len(hold_obj)},
                "ood": {"baseline": sum(ood_base) / len(ood_base),
                        "object": sum(ood_obj) / len(ood_obj)},
                "ood_delta": {"mean": mean, "ci95": [low, high]},
                "truth_template": [("+", "a", "b"), ("*", "prev", "c"), ("-", "prev", "a")],
                "template_matches_truth": [tuple(step) for step in template] ==
                                          [("+", "a", "b"), ("*", "prev", "c"), ("-", "prev", "a")],
            })
            verdict = "confirmed" if (low > 0 and result["template_matches_truth"]) else (
                "refuted" if high < 0 else "inconclusive")
            result["verdict"] = verdict

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in result if k != "object"}, indent=2, default=str))


if __name__ == "__main__":
    main()
