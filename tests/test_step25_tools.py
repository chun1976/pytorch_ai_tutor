#!/usr/bin/env python3
"""Step 25: tool contract, error taxonomy and idempotency."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_STEP25 = Path(__file__).parent.parent / "step25"
if str(_STEP25) not in sys.path:
    sys.path.insert(0, str(_STEP25))

import eval_tools  # noqa: E402
import tool_runtime as tools  # noqa: E402
from tool_schema import ToolArgumentError, schema_for_prompt, validate  # noqa: E402


def test_validate_rejects_missing_and_wrong_type():
    with pytest.raises(ToolArgumentError) as missing:
        validate("kb_search", {})
    assert missing.value.path == "query"

    with pytest.raises(ToolArgumentError) as wrong:
        validate("kb_search", {"query": "memory", "top_k": "3"})
    assert wrong.value.path == "top_k"


def test_validate_rejects_extra_fields_and_unknown_tool():
    with pytest.raises(ToolArgumentError):
        validate("calc", {"expression": "1+1", "shell": "rm -rf /"})
    with pytest.raises(ToolArgumentError) as unknown:
        validate("nope", {})
    assert unknown.value.path == "tool"


def test_schema_for_prompt_matches_contract():
    listed = {entry["name"] for entry in schema_for_prompt()}
    assert listed == {"kb_search", "calc", "read_file", "weather"}


def test_calc_blocks_code_execution():
    response = tools.call("calc", {"expression": "__import__('os').system('ls')"})
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_arguments"


def test_read_file_cannot_escape_workspace():
    response = tools.call("read_file", {"path": "../schema.py"})
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_arguments"


def test_missing_file_is_not_found():
    response = tools.call("read_file", {"path": "nope.txt"})
    assert response["error"]["code"] == "not_found"


def test_transient_failure_retries_once(monkeypatch):
    monkeypatch.setenv("TOOL_WEATHER_DOWN", "1")
    response = tools.call("weather", {"city": "Beijing"})
    assert response["ok"] is False
    assert response["error"]["code"] == "unavailable"
    assert response["meta"]["attempt"] == 2      # exactly one retry


def test_timeout_is_reported(monkeypatch):
    monkeypatch.setenv("TOOL_SLOW", "1")
    response = tools.call("weather", {"city": "Beijing"}, timeout_ms=1)
    assert response["error"]["code"] == "timeout"


def test_idempotency_returns_cached_result():
    first = tools.call("calc", {"expression": "2+2"}, idempotency_key="k-1")
    second = tools.call("calc", {"expression": "2+2"}, idempotency_key="k-1")
    assert first["ok"] and second["ok"]
    assert second["meta"]["cached"] is True


def test_calc_arithmetic_errors_are_invalid_arguments():
    response = tools.call("calc", {"expression": "1/0"})
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_arguments"


def test_eval_task_set_has_50_unique_tasks():
    tasks = eval_tools.TASKS
    assert len(tasks) == 50
    assert len({task["id"] for task in tasks}) == 50
    calls = {(task["tool"], tuple(sorted(task["args"].items()))) for task in tasks}
    assert len(calls) == 50                      # no duplicate calls
    ids = {task["id"] for task in tasks}
    assert set(eval_tools.EXPECT_ERROR) <= ids
