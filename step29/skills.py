#!/usr/bin/env python3
"""Step 29: build two skill candidates and gate them (one accepted, one rejected)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for folder in ("step25", "step27"):
    path = str(_ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)

import tool_runtime  # noqa: E402
from registry import Registry, call  # noqa: E402

SAMPLES = [(2, 3, 4), (5, 1, 3), (7, 2, 2), (9, 4, 5), (3, 6, 3)]


def _payload(name: str, expression: str) -> dict:
    return {"name": name, "version": "1.0.0",
            "signature": {"inputs": {"a": "num", "b": "num", "c": "num"},
                          "outputs": {"value": "num"}},
            "steps": [{"tool": "calc", "args": {"expression": expression}}],
            "requires": ["calc"]}


def _check(obj, samples) -> int:
    passed = 0
    for a, b, c in samples:
        expected = (a + b) * c - a
        result = call(obj, {"a": a, "b": b, "c": c}, tool_runtime)
        if result["ok"] and abs(result["output"]["value"] - expected) < 1e-9:
            passed += 1
    return passed


def build(root: Path) -> tuple[Registry, dict]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "chain_three.json").write_text(
        json.dumps(_payload("chain_three", "(({a}+{b})*{c}-{a})")), encoding="utf-8")
    (root / "chain_three_wrong.json").write_text(
        json.dumps(_payload("chain_three_wrong", "({a}+{b})*{c}")), encoding="utf-8")

    registry = Registry(root)
    accepted, rejected = [], []
    for name in ("chain_three", "chain_three_wrong"):
        obj = registry.resolve(name, "1.0.0")
        passed = _check(obj, SAMPLES)
        record = {"name": name, "passed": passed, "total": len(SAMPLES)}
        (accepted if passed == len(SAMPLES) else rejected).append(record)
    return registry, {"accepted": accepted, "rejected": rejected}
