#!/usr/bin/env python3
"""Step 22.3: composing agents — Agent-as-Tool and planner/executor.

Both are deliberately thin: composition is where systems fail silently, so the
module keeps the contract explicit (what goes in, what comes out, what is
budgeted) and leaves tracing to the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from agent_core import Policy, ReActLoop, ToolRegistry, ToolSpec, trajectory_text


@dataclass
class SubAgent:
    name: str
    description: str
    policy: Policy
    registry: ToolRegistry
    max_steps: int = 6

    def run(self, task: str) -> dict:
        state = ReActLoop(self.policy, self.registry, max_steps=self.max_steps).run(task)
        return {"task": task, "final": state.final,
                "steps": len(state.steps), "trajectory": trajectory_text(state)}


def as_tool(agent: SubAgent, template: str = "{task}") -> ToolSpec:
    """Expose a sub-agent as a tool: the parent only sees a string result."""
    def call(task: str) -> str:
        result = agent.run(template.format(task=task))
        return f"{result['final']}"

    return ToolSpec(name=agent.name, description=agent.description,
                    parameters={"task": "交给该子 Agent 的任务"},
                    fn=call, required=("task",))


@dataclass
class PlannerExecutor:
    """Split a task into ordered subtasks, run each with a sub-agent."""

    planner: Callable[[str], list[str]]
    executor: Callable[[str], str]
    max_subtasks: int = 5

    def run(self, task: str) -> dict:
        subtasks = self.planner(task)[:self.max_subtasks]
        results = [{"subtask": subtask, "result": self.executor(subtask)}
                   for subtask in subtasks]
        return {"task": task, "subtasks": results,
                "final": results[-1]["result"] if results else ""}
