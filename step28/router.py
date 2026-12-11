#!/usr/bin/env python3
"""Step 28: two-level routing. Try the small peer, escalate once, never loop."""
from __future__ import annotations

import time

from executor import ExecutorError, LocalExecutor
from trace import Trace

COST_WEIGHTS = {"small": 1, "planner": 3}


class Router:
    def __init__(self, small: LocalExecutor, planner: LocalExecutor,
                 trace: Trace | None = None):
        self.small = small
        self.planner = planner
        self.trace = trace or Trace()

    def run(self, payload: dict) -> dict:
        started = time.perf_counter()
        usage = {"calls": 0, "cost": 0, "escalated": False}
        try:
            result = self.small.run(payload)
            usage["calls"] += 1
            usage["cost"] += COST_WEIGHTS["small"]
            self.trace.emit("small_ok", name=self.small.name)
        except ExecutorError as exc:
            usage["calls"] += 1
            usage["cost"] += COST_WEIGHTS["small"]
            if exc.code != "unavailable":       # hard error: no escalation, no retry
                return {"ok": False, "error": {"code": exc.code, "message": str(exc)},
                        "usage": usage, "ms": round((time.perf_counter() - started) * 1000, 1)}
            usage["escalated"] = True
            self.trace.emit("escalate", reason=exc.code)
            try:
                result = self.planner.run(payload)
                usage["calls"] += 1
                usage["cost"] += COST_WEIGHTS["planner"]
                self.trace.emit("planner_ok", name=self.planner.name)
            except ExecutorError as inner:
                usage["calls"] += 1
                usage["cost"] += COST_WEIGHTS["planner"]
                return {"ok": False, "error": {"code": inner.code, "message": str(inner)},
                        "usage": usage, "ms": round((time.perf_counter() - started) * 1000, 1)}
        return {"ok": True, "result": result, "error": None, "usage": usage,
                "ms": round((time.perf_counter() - started) * 1000, 2)}


def run_single(planner: LocalExecutor, payload: dict) -> dict:
    """Baseline: no routing, everything goes to the planner."""
    started = time.perf_counter()
    try:
        result = planner.run(payload)
    except ExecutorError as exc:
        return {"ok": False, "error": {"code": exc.code, "message": str(exc)},
                "usage": {"calls": 1, "cost": COST_WEIGHTS["planner"], "escalated": False},
                "ms": round((time.perf_counter() - started) * 1000, 2)}
    return {"ok": True, "result": result, "error": None,
            "usage": {"calls": 1, "cost": COST_WEIGHTS["planner"], "escalated": False},
            "ms": round((time.perf_counter() - started) * 1000, 2)}
