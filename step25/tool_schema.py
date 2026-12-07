#!/usr/bin/env python3
"""Step 25: tool contracts — JSON Schema first, implementation second.

The error taxonomy is closed on purpose: a new string means a new failure mode,
which must be argued for, not invented at a call site.
"""
from __future__ import annotations

from typing import Any

import jsonschema

ERROR_CODES = ("invalid_arguments", "timeout", "not_found", "unavailable", "internal")

TOOLS: dict[str, dict[str, Any]] = {
    "kb_search": {
        "description": "Search the local knowledge base",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 2, "maxLength": 200},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "timeout_ms": 2000,
        "idempotent": True,
    },
    "calc": {
        "description": "Evaluate an arithmetic expression",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "minLength": 1, "maxLength": 200},
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        "timeout_ms": 1000,
        "idempotent": True,
    },
    "read_file": {
        "description": "Read a file from the tool workspace",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "pattern": r"^[A-Za-z0-9_./-]+$"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "timeout_ms": 1500,
        "idempotent": True,
    },
    "weather": {
        "description": "Mock weather lookup",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 1, "maxLength": 40},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
        "timeout_ms": 3000,
        "idempotent": True,
    },
}


class ToolArgumentError(ValueError):
    def __init__(self, path: str, message: str):
        super().__init__(f"{path}: {message}")
        self.path = path


def validate(tool: str, arguments: dict) -> dict:
    """Return normalised arguments or raise ToolArgumentError with a field path."""
    if tool not in TOOLS:
        raise ToolArgumentError("tool", f"unknown tool '{tool}'")
    schema = TOOLS[tool]["parameters"]
    try:
        jsonschema.validate(arguments, schema)
    except jsonschema.ValidationError as exc:
        if exc.validator == "required":
            # message: "'query' is a required property"
            path = exc.message.split("'")[1]
        else:
            path = ".".join(str(part) for part in exc.absolute_path) or "arguments"
        raise ToolArgumentError(path, exc.message) from exc
    normalised = dict(arguments)
    if tool == "kb_search":
        normalised.setdefault("top_k", 5)
    return normalised


def schema_for_prompt() -> list[dict]:
    """The tool list an LLM would see (same source of truth as validation)."""
    return [{"name": name, "description": spec["description"],
             "parameters": spec["parameters"]} for name, spec in TOOLS.items()]
