#!/usr/bin/env python3
"""Step 29 task set: 10 memory-only, 10 skill-only, 20 that need both."""
from __future__ import annotations

import random


def build_tasks() -> list[dict]:
    rng = random.Random(29)
    tasks: list[dict] = []

    for i in range(10):
        value = f"gamma{i}"
        tasks.append({"id": f"m{i:02d}", "group": "memory",
                      "question": f"which framework does memory-project {i} use?",
                      "expected": value, "fact": f"memory-project {i} uses framework {value}"})

    for i in range(10):
        a, b, c = rng.randint(2, 9), rng.randint(1, 9), rng.randint(2, 5)
        tasks.append({"id": f"s{i:02d}", "group": "skill", "a": a, "b": b, "c": c,
                      "expected": (a + b) * c - a})

    for i in range(20):
        a, b, c = rng.randint(2, 9), rng.randint(1, 9), rng.randint(2, 5)
        tasks.append({"id": f"b{i:02d}", "group": "both", "a": a, "b": b, "c": c,
                      "expected": (a + b) * c - a,
                      "question": f"what scale does memory-project {i} use?",
                      "fact": f"memory-project {i} scale is {c}"})
    return tasks
