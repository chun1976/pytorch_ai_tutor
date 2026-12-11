#!/usr/bin/env python3
"""Step 28: executors. Small ones refuse what they cannot do — that triggers escalation."""
from __future__ import annotations

import sys
from pathlib import Path

_STEP25 = Path(__file__).resolve().parents[1] / "step25"
if str(_STEP25) not in sys.path:
    sys.path.insert(0, str(_STEP25))

import tool_runtime  # noqa: E402


class ExecutorError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class LocalExecutor:
    """A peer that exposes a capability set; unknown task kinds return `unavailable`."""

    def __init__(self, name: str, capabilities: list[str]):
        self.name = name
        self.capabilities = capabilities

    def run(self, payload: dict) -> dict:
        kind = payload.get("kind")
        if kind not in self.capabilities:
            raise ExecutorError("unavailable", f"{self.name} cannot handle '{kind}'")
        if kind == "calc":
            response = tool_runtime.call("calc", {"expression": payload["expression"]})
            if not response["ok"]:
                raise ExecutorError(response["error"]["code"], response["error"]["message"])
            return {"value": response["result"]["value"]}
        if kind == "kb":
            response = tool_runtime.call("kb_search", {"query": payload["query"]})
            if not response["ok"]:
                raise ExecutorError(response["error"]["code"], response["error"]["message"])
            return {"hits": response["result"]["hits"]}
        raise ExecutorError("invalid_arguments", f"unknown kind {kind}")
