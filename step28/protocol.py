#!/usr/bin/env python3
"""Step 28: task state machine. Cooperative cancel only — no thread killing."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

STATES = ("submitted", "working", "completed", "failed", "canceled")
FINAL = {"completed", "failed", "canceled"}


@dataclass
class Task:
    id: str
    prompt: str
    budget: dict = field(default_factory=dict)
    state: str = "submitted"
    result: dict | None = None
    error: dict | None = None
    usage: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    canceled: bool = False


class TaskStore:
    """In-memory store; the HTTP layer is deliberately thin."""

    def __init__(self):
        self._tasks: dict[str, Task] = {}
        self._lock = threading.Lock()

    def create(self, prompt: str, budget: dict | None = None) -> Task:
        task = Task(id=f"t_{uuid.uuid4().hex[:8]}", prompt=prompt, budget=dict(budget or {}))
        with self._lock:
            self._tasks[task.id] = task
        return task

    def get(self, task_id: str) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

    def transition(self, task_id: str, state: str, **fields) -> Task:
        if state not in STATES:
            raise ValueError(f"invalid_arguments: unknown state {state}")
        with self._lock:
            task = self._tasks[task_id]
            if task.state in FINAL:
                return task                     # terminal states are immutable
            task.state = state
            for key, value in fields.items():
                setattr(task, key, value)
            return task

    def cancel(self, task_id: str) -> bool:
        """Cooperative: mark canceled; the worker checks `should_stop` before each call."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state in FINAL:
                return False
            task.canceled = True
            task.state = "canceled"
            return True

    def should_stop(self, task_id: str) -> bool:
        task = self.get(task_id)
        return task is None or task.canceled
