#!/usr/bin/env python3
"""Step 29 agent: same tools, four arms (baseline / memory / skills / both)."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for folder in ("step25", "step26", "step27"):
    path = str(_ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)

import tool_runtime  # noqa: E402
from memory_store import MemoryStore  # noqa: E402
from registry import Registry, call  # noqa: E402


def _limited_planner(task: dict) -> float | None:
    """Two calls only: enough for shallow tasks, never for the 3-step chain."""
    a, b, c = task["a"], task["b"], task["c"]
    first = a + b
    second = first * c
    return second if c == 1 else None          # deliberately incomplete


class Agent:
    def __init__(self, memory: MemoryStore | None = None, skills: Registry | None = None):
        self.memory = memory
        self.skills = skills

    def answer(self, task: dict) -> dict:
        calls = 0
        if task["group"] == "memory":
            if self.memory is None:
                # the lookup is still attempted, so it costs one call
                return {"ok": False, "calls": 1, "answer": "unknown"}
            hits = self.memory.search(task["question"], limit=1)
            calls += 1
            answer = hits[0]["content"] if hits else "unknown"
            return {"ok": task["expected"] in answer, "calls": calls, "answer": answer}

        if task["group"] == "skill":
            if self.skills is not None:
                obj = self.skills.resolve("chain_three", "1.0.0")
                result = call(obj, {"a": task["a"], "b": task["b"], "c": task["c"]}, tool_runtime)
                calls += len(result.get("trace", [])) or 1
                value = result.get("output", {}).get("value") if result.get("ok") else None
                return {"ok": value is not None and math.isclose(value, task["expected"]),
                        "calls": calls, "answer": value}
            value = _limited_planner(task)
            calls += 2
            return {"ok": value is not None and math.isclose(value, task["expected"]),
                    "calls": calls, "answer": value}

        # both: memory supplies c, skills do the chain
        c = task["c"]
        if self.memory is not None:
            hits = self.memory.search(task["question"], limit=1)
            calls += 1
            match = re.search(r"scale is (\d+)", hits[0]["content"]) if hits else None
            if match:
                c = int(match.group(1))
        if self.skills is not None and c == task["c"]:
            obj = self.skills.resolve("chain_three", "1.0.0")
            result = call(obj, {"a": task["a"], "b": task["b"], "c": c}, tool_runtime)
            calls += len(result.get("trace", [])) or 1
            value = result.get("output", {}).get("value") if result.get("ok") else None
            return {"ok": value is not None and math.isclose(value, task["expected"]),
                    "calls": calls, "answer": value}
        value = _limited_planner({**task, "c": c})
        calls += 2
        return {"ok": value is not None and math.isclose(value, task["expected"]),
                "calls": calls, "answer": value}
