#!/usr/bin/env python3
"""Step 22.2: policy backed by an OpenAI-compatible chat model (SiliconFlow).

The course's own π (Step 12/13) is a char-level model with EM≈0, so the *real*
policy runs on a hosted model. What this module demonstrates is the part a small
model would otherwise hide: strict JSON action format, parsing, validation, and
feeding errors back for a retry.

Env: SILICONFLOW_API_KEY. Model default: Qwen/Qwen3-8B (free at the time of
writing); any OpenAI-compatible endpoint works via --base-url.
"""
from __future__ import annotations

import json
import os
import time

import httpx

from agent_core import AgentState, ToolRegistry

DEFAULT_BASE = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "Qwen/Qwen3-8B"


def extract_json(text: str) -> dict:
    """Find the first balanced JSON object; string-aware brace matching."""
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:index + 1])
    raise ValueError("unbalanced JSON object")


def validate_action(action: dict, registry: ToolRegistry) -> dict:
    if "final" in action:
        return {"final": str(action["final"]),
                "thought": str(action.get("thought", ""))}
    tool = action.get("tool")
    if not isinstance(tool, str) or tool not in registry.names():
        raise ValueError(f"tool must be one of {registry.names()}")
    args = action.get("args", {})
    if not isinstance(args, dict):
        raise ValueError("args must be an object")
    return {"thought": str(action.get("thought", "")), "tool": tool, "args": args}


class SiliconFlowPolicy:
    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE,
                 api_key: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 512, timeout: float = 60.0,
                 max_retries: int = 2, transport: httpx.BaseTransport | None = None) -> None:
        self.api_key = api_key or os.environ.get("SILICONFLOW_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("SILICONFLOW_API_KEY is not set")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.client = httpx.Client(timeout=timeout, transport=transport)
        self.base_url = base_url.rstrip("/")
        self.stats = {"calls": 0, "retries": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "latency_s": 0.0}

    # -- prompt ------------------------------------------------------------
    def _messages(self, state: AgentState, registry: ToolRegistry,
                  feedback: str | None = None) -> list[dict]:
        system = (
            "你是一个会使用工具的 Agent。可用工具：\n"
            + json.dumps(registry.schemas(), ensure_ascii=False, indent=1)
            + "\n\n每一步只输出一个 JSON 对象，不要代码块、不要额外文本：\n"
            '  {"thought": "...", "tool": "<name>", "args": {...}}\n'
            '或结束：{"thought": "...", "final": "<答案>"}\n'
            "规则：工具名必须在列表中；args 只能包含 schema 里的参数；"
            "拿到足够信息就立刻 final。")
        if state.memory_context:
            system += "\n\n记忆上下文：\n" + state.memory_context
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": f"任务：{state.task}"}]
        for step in state.steps:
            if step.tool:
                messages.append({"role": "assistant",
                                 "content": json.dumps(
                                     {"thought": step.thought, "tool": step.tool,
                                      "args": step.args}, ensure_ascii=False)})
                messages.append({"role": "tool", "content": step.observation or
                                 (step.error or "")})
        if feedback:
            messages.append({"role": "user", "content": feedback})
        return messages

    # -- policy ------------------------------------------------------------
    def act(self, state: AgentState, registry: ToolRegistry) -> dict:
        feedback = None
        for attempt in range(self.max_retries + 1):
            content = self._chat(self._messages(state, registry, feedback))
            try:
                action = extract_json(content)
                return validate_action(action, registry)
            except (ValueError, json.JSONDecodeError) as exc:
                self.stats["retries"] += 1
                feedback = (f"上一次输出无法解析（{exc}）。只输出一个合法 JSON 对象，"
                            "不要代码块。")
        raise RuntimeError(f"policy failed to produce a valid action after "
                           f"{self.max_retries + 1} attempts")

    def _chat(self, messages: list[dict]) -> str:
        payload = {"model": self.model, "messages": messages,
                   "temperature": self.temperature, "max_tokens": self.max_tokens}
        started = time.perf_counter()
        response = self.client.post(f"{self.base_url}/chat/completions",
                                    headers={"Authorization": f"Bearer {self.api_key}",
                                             "Content-Type": "application/json"},
                                    json=payload)
        self.stats["latency_s"] += time.perf_counter() - started
        self.stats["calls"] += 1
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        self.stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
        self.stats["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
        message = data["choices"][0]["message"]
        # Qwen3 exposes chain-of-thought separately; only `content` is the action.
        return message.get("content") or ""
