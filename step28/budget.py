#!/usr/bin/env python3
"""Step 28: three-dimensional budget (calls / tokens / wall clock)."""
from __future__ import annotations

import time


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, calls: int | None = None, tokens: int | None = None,
                 wall_ms: int | None = None):
        self.limit_calls = calls
        self.limit_tokens = tokens
        self.limit_wall_ms = wall_ms
        self.calls = 0
        self.tokens = 0
        self.started = time.perf_counter()

    def spend(self, calls: int = 1, tokens: int = 0) -> None:
        self.calls += calls
        self.tokens += tokens
        if self.limit_calls is not None and self.calls > self.limit_calls:
            raise BudgetExceeded(f"calls>{self.limit_calls}")
        if self.limit_tokens is not None and self.tokens > self.limit_tokens:
            raise BudgetExceeded(f"tokens>{self.limit_tokens}")
        if self.limit_wall_ms is not None and self.elapsed_ms > self.limit_wall_ms:
            raise BudgetExceeded(f"wall>{self.limit_wall_ms}ms")

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    def usage(self) -> dict:
        return {"calls": self.calls, "tokens": self.tokens,
                "ms": round(self.elapsed_ms, 1)}
