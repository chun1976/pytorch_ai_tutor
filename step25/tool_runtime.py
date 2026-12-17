#!/usr/bin/env python3
"""Step 25: a tiny tool runtime with a closed error taxonomy.

Invariants:
  - every call returns the same envelope shape (ok / result / error / meta);
  - retries happen at most once, and only for transient codes;
  - a call with an idempotency key returns the cached result on replay.
"""
from __future__ import annotations

import ast
import hashlib
import os
import time
from pathlib import Path
from typing import Any, Callable

from tool_schema import TOOLS, ToolArgumentError, validate

KB_DIR = Path(__file__).resolve().parent / "kb"

_KB: list[dict[str, str]] = [
    {"id": "k1", "title": "memory tool", "text": "Anthropic memory tool stores facts in files across sessions"},
    {"id": "k2", "title": "compaction", "text": "server-side compaction summarises older turns at a token threshold"},
    {"id": "k3", "title": "sessions", "text": "OpenAI Agents SDK sessions store conversation history, not user facts"},
    {"id": "k4", "title": "adk state", "text": "Google ADK state uses user, app and temp prefixes"},
    {"id": "k5", "title": "a2a", "text": "A2A exposes an AgentCard with capabilities and task states"},
    {"id": "k6", "title": "forgetting", "text": "selective forgetting is a benchmarked memory competency"},
]

TRANSIENT = {"timeout", "unavailable"}


class ToolError(RuntimeError):
    def __init__(self, code: str, message: str):
        if code not in ("invalid_arguments", "timeout", "not_found", "unavailable", "internal"):
            raise ValueError(f"unknown error code: {code}")
        super().__init__(message)
        self.code = code
        self.message = message


def _kb_search(query: str, top_k: int = 5) -> dict:
    words = {w for w in query.lower().split() if w}
    scored = []
    for item in _KB:
        hay = (item["title"] + " " + item["text"]).lower()
        score = sum(hay.count(w) for w in words)
        if score:
            scored.append((score, item))
    scored.sort(key=lambda pair: -pair[0])
    return {"hits": [item for _, item in scored[:top_k]], "total": len(scored)}


_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
            ast.USub, ast.UAdd)


def _calc(expression: str) -> dict:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError("invalid_arguments", f"expression: {exc.msg}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ToolError("invalid_arguments", f"expression: unsupported node {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ToolError("invalid_arguments", "expression: only numbers are allowed")
    try:
        value = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {})  # noqa: S307
    except (ZeroDivisionError, OverflowError) as exc:
        raise ToolError("invalid_arguments", f"expression: {type(exc).__name__}") from exc
    return {"value": value}


def _read_file(path: str) -> dict:
    target = (KB_DIR / path).resolve()
    if not str(target).startswith(str(KB_DIR.resolve())):
        raise ToolError("invalid_arguments", "path: escapes the tool workspace")
    if not target.is_file():
        raise ToolError("not_found", f"path: {path} does not exist")
    return {"path": path, "content": target.read_text(encoding="utf-8")[:4000]}


def _weather(city: str) -> dict:
    if os.environ.get("TOOL_WEATHER_DOWN") == "1":
        raise ToolError("unavailable", "weather service is down")
    seed = int(hashlib.sha256(city.lower().encode()).hexdigest()[:4], 16)
    return {"city": city, "temp_c": 8 + seed % 22, "sky": ["clear", "cloudy", "rain"][seed % 3]}


IMPL: dict[str, Callable[..., dict]] = {
    "kb_search": _kb_search,
    "calc": _calc,
    "read_file": _read_file,
    "weather": _weather,
}

_CACHE: dict[str, dict] = {}


def call(tool: str, arguments: dict, *, idempotency_key: str | None = None,
         timeout_ms: int | None = None) -> dict:
    started = time.perf_counter()
    attempts = 0
    if idempotency_key and idempotency_key in _CACHE:
        cached = dict(_CACHE[idempotency_key])
        cached["meta"] = {**cached["meta"], "cached": True, "attempt": 0}
        return cached

    while attempts < 2:
        attempts += 1
        try:
            if os.environ.get("TOOL_SLOW") == "1":
                time.sleep(0.05)
            normalised = validate(tool, arguments)
            result = IMPL[tool](**normalised)
            response = {"ok": True, "result": result, "error": None,
                        "meta": {"elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                                 "attempt": attempts, "cached": False}}
            break
        except ToolArgumentError as exc:
            response = {"ok": False, "result": None,
                        "error": {"code": "invalid_arguments", "path": exc.path,
                                  "message": str(exc)},
                        "meta": {"elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                                 "attempt": attempts, "cached": False}}
            break
        except ToolError as exc:
            code = exc.code
            if code in TRANSIENT and attempts < 2:
                continue
            response = {"ok": False, "result": None,
                        "error": {"code": code, "message": exc.message},
                        "meta": {"elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                                 "attempt": attempts, "cached": False}}
            break
        except Exception as exc:  # noqa: BLE001
            response = {"ok": False, "result": None,
                        "error": {"code": "internal", "message": type(exc).__name__},
                        "meta": {"elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                                 "attempt": attempts, "cached": False}}
            break

    timeout_ms = timeout_ms or TOOLS.get(tool, {}).get("timeout_ms", 3000)
    if response["meta"]["elapsed_ms"] > timeout_ms and response["ok"]:
        response = {"ok": False, "result": None,
                    "error": {"code": "timeout", "message": f"exceeded {timeout_ms}ms"},
                    "meta": {**response["meta"], "timeout_ms": timeout_ms}}
    if idempotency_key and response["ok"]:
        _CACHE[idempotency_key] = response
    return response
