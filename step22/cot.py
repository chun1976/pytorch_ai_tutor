#!/usr/bin/env python3
"""Step 22.6: chain-of-thought + self-consistency.

A solver is any callable ``task -> answer``. Sampling k answers and taking the
majority is the cheap, honest version of self-consistency; the module reports
agreement so a low-agreement majority is not mistaken for confidence.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable


def majority_vote(answers: list[str]) -> tuple[str, int, float]:
    counts = Counter(answers)
    answer, votes = counts.most_common(1)[0]
    return answer, votes, votes / len(answers)


def self_consistency(solve: Callable[[str], str], task: str, samples: int = 5) -> dict:
    answers = [solve(task) for _ in range(samples)]
    answer, votes, agreement = majority_vote(answers)
    return {"answer": answer, "votes": votes, "samples": samples,
            "agreement": round(agreement, 3), "all": answers}


def cot_trace(task: str, steps: list[str]) -> str:
    lines = [f"任务：{task}", "推理："]
    lines += [f"{index}. {step}" for index, step in enumerate(steps, start=1)]
    return "\n".join(lines)


def build_cot_prompt(task: str, memory_context: str = "") -> str:
    parts = []
    if memory_context:
        parts.append("已知记忆：\n" + memory_context)
    parts.append(
        "请先用编号列出推理步骤，再给最终答案。\n"
        "最后一行必须是：答案：<结果>\n"
        f"任务：{task}")
    return "\n\n".join(parts)


def extract_answer(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        if "答案：" in line:
            return line.split("答案：", 1)[1].strip()
    return None
