#!/usr/bin/env python3
"""Step 27: knowledge objects as versioned, callable units (DLL semantics)."""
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

import tool_runtime  # noqa: E402
from registry import Registry, call, parse_version, satisfies  # noqa: E402

OBJECTS = _ROOT / "step27" / "objects"


@pytest.fixture()
def registry():
    return Registry(OBJECTS)


def test_semver_helpers():
    assert parse_version("1.2.3") == (1, 2, 3)
    assert satisfies("1.1.0", "^1.0.0")
    assert satisfies("2.0.0", "^2.0.0")
    assert not satisfies("2.0.0", "^1.0.0")
    assert satisfies("1.0.0", "1.0.0")


def test_resolve_picks_highest_compatible(registry):
    assert registry.resolve("add_2_3").version == "1.1.0"
    assert registry.resolve("add_2_3", "1.0.0").version == "1.0.0"


def test_call_returns_output_and_trace(registry):
    obj = registry.resolve("add_2_3")
    result = call(obj, {"a": 2, "b": 3}, tool_runtime)
    assert result["ok"] is True
    assert result["output"]["value"] == 5
    assert result["trace"][0]["tool"] == "calc"
    assert result["version"] == "1.1.0"


def test_call_is_repeatable(registry):
    obj = registry.resolve("add_2_3")
    first = call(obj, {"a": 2, "b": 3}, tool_runtime)
    second = call(obj, {"a": 2, "b": 3}, tool_runtime)
    assert first["output"] == second["output"]
    assert first["version"] == second["version"]


def test_missing_input_does_not_raise(registry):
    obj = registry.resolve("add_2_3")
    result = call(obj, {"a": 2}, tool_runtime)          # b missing
    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_arguments"


def test_verifier_rejection_is_contained(tmp_path):
    (tmp_path / "bad.json").write_text(json.dumps({
        "name": "bad", "version": "1.0.0",
        "signature": {"inputs": {"a": "number"}, "outputs": {"value": "number"}},
        "steps": [{"tool": "calc", "args": {"expression": "{a}+1"}}],
        "verifier": {"tool": "calc", "args": {"expression": "{a}+1"},
                     "expect": {"value": 999}},
    }))
    registry = Registry(tmp_path)
    result = call(registry.resolve("bad"), {"a": 1}, tool_runtime)
    assert result["ok"] is False
    assert result["error"]["code"] == "verification_failed"


def test_unknown_object_is_key_error(registry):
    with pytest.raises(KeyError):
        registry.resolve("does_not_exist")
