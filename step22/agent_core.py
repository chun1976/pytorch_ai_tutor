#!/usr/bin/env python3
"""Step 22.1: Agent core from scratch — state, tools, ReAct loop.

No LangChain/LlamaIndex. A policy returns one of two actions:

    {"thought": "...", "tool": "calc", "args": {"expression": "(12+8)*3"}}
    {"final": "60"}

The loop validates the action, executes the tool, appends the observation, and
stops at ``final``, ``max_steps``, or too many consecutive errors. Policies are
pluggable: ``ScriptedPolicy`` for tests, the LLM policy in ``policy_llm.py`` for
real runs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


class AgentError(RuntimeError):
    pass


class ToolNotFound(AgentError):
    pass


class ToolArgumentError(AgentError):
    pass


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]          # param name → description
    fn: Callable[..., Any]
    required: tuple[str, ...] = ()

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters, "required": list(self.required)}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.calls = 0

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise AgentError(f"duplicate tool: {spec.name}")
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict]:
        return [self._tools[name].schema() for name in self.names()]

    def execute(self, name: str, args: dict) -> str:
        if name not in self._tools:
            raise ToolNotFound(f"unknown tool: {name}")
        spec = self._tools[name]
        missing = [key for key in spec.required if key not in args]
        if missing:
            raise ToolArgumentError(f"{name}: missing args {missing}")
        extra = [key for key in args if key not in spec.parameters]
        if extra:
            raise ToolArgumentError(f"{name}: unexpected args {extra}")
        self.calls += 1
        result = spec.fn(**args)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


@dataclass
class Message:
    role: str
    content: str


@dataclass
class Step:
    index: int
    thought: str
    tool: str | None
    args: dict
    observation: str | None
    error: str | None = None


@dataclass
class AgentState:
    task: str
    messages: list[Message] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    memory_context: str = ""
    max_steps: int = 6
    final: str | None = None


class Policy(Protocol):
    def act(self, state: AgentState, registry: ToolRegistry) -> dict:
        ...


class ScriptedPolicy:
    """Deterministic policy: a queue of pre-written actions (for tests/demos)."""

    def __init__(self, actions: list[dict]) -> None:
        self.actions = list(actions)
        self.index = 0

    def act(self, state: AgentState, registry: ToolRegistry) -> dict:
        if self.index >= len(self.actions):
            return {"final": "(script exhausted)"}
        action = self.actions[self.index]
        self.index += 1
        return action


class ReActLoop:
    def __init__(self, policy: Policy, registry: ToolRegistry, max_steps: int = 6,
                 max_consecutive_errors: int = 2) -> None:
        self.policy = policy
        self.registry = registry
        self.max_steps = max_steps
        self.max_consecutive_errors = max_consecutive_errors

    def run(self, task: str, memory_context: str = "") -> AgentState:
        state = AgentState(task=task, memory_context=memory_context, max_steps=self.max_steps)
        errors = 0
        for step_index in range(1, self.max_steps + 1):
            action = self.policy.act(state, self.registry)
            thought = str(action.get("thought", ""))
            if "final" in action:
                state.final = str(action["final"])
                state.steps.append(Step(step_index, thought, None, {}, None))
                break
            tool = action.get("tool")
            args = action.get("args") or {}
            if not isinstance(args, dict):
                raise AgentError(f"args must be an object, got {type(args).__name__}")
            try:
                observation = self.registry.execute(tool, args)
                state.steps.append(Step(step_index, thought, tool, args, observation))
                errors = 0
            except AgentError as exc:
                errors += 1
                state.steps.append(Step(step_index, thought, tool, args, None, str(exc)))
                if errors >= self.max_consecutive_errors:
                    state.final = f"failed: {exc}"
                    break
        if state.final is None:
            state.final = "max_steps reached"
        return state


def trajectory_text(state: AgentState) -> str:
    lines = [f"task: {state.task}"]
    for step in state.steps:
        lines.append(f"[{step.index}] thought={step.thought}")
        if step.tool:
            lines.append(f"    call {step.tool}({json.dumps(step.args, ensure_ascii=False)})")
        if step.observation is not None:
            lines.append(f"    obs {step.observation}")
        if step.error:
            lines.append(f"    err {step.error}")
    lines.append(f"final: {state.final}")
    return "\n".join(lines)
