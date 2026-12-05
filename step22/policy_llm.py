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
import re
import time

import httpx

from agent_core import AgentState, ToolRegistry

DEFAULT_BASE = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "Qwen/Qwen3-8B"


def find_json_block(text: str) -> str:
    """Return the first balanced ``{...}`` block (string-aware brace matching)."""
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
                return text[start:index + 1]
    raise ValueError("unbalanced JSON object")


def extract_json(text: str) -> dict:
    return json.loads(find_json_block(text))


def load_lenient(blob: str) -> dict:
    """json.loads, with a single-quote fallback for model output like {'final': 'x'}."""
    try:
        payload = json.loads(blob)
    except json.JSONDecodeError:
        if "'" in blob and '"' not in blob:
            payload = json.loads(blob.replace("'", '"'))
        else:
            raise
    if not isinstance(payload, dict):
        raise ValueError("JSON root must be an object")
    return payload


def validate_action(action: dict, registry: ToolRegistry) -> dict:
    """Accept the common function-calling shapes:

    {"final": "..."} / {"thought": ..., "tool": ..., "args": ...}
    {"action": {"tool"|"name": ..., "args"|"arguments": ...}}
    {"tool_call": {...}}
    """
    thought = str(action.get("thought", ""))
    has_tool = any(key in action for key in ("tool", "action", "tool_call"))
    if "final" in action and has_tool:
        raise ValueError("decision cannot contain both final and a tool call")
    if "final" in action:
        return {"final": str(action["final"]), "thought": thought}

    payload = action.get("action") or action.get("tool_call") or action
    if not isinstance(payload, dict):
        raise ValueError("action must be an object")
    tool = payload.get("tool") or payload.get("name")
    args = payload.get("args", payload.get("arguments", {}))
    if not isinstance(tool, str) or tool not in registry.names():
        raise ValueError(f"tool must be one of {registry.names()}")
    if not isinstance(args, dict):
        raise ValueError("args must be an object")
    return {"thought": thought, "tool": tool, "args": args}


def parse_action(text: str, registry: ToolRegistry) -> dict:
    return validate_action(load_lenient(find_json_block(text)), registry)


def render_prompt(state: AgentState, registry: ToolRegistry) -> str:
    """Plain-text prompt used by the offline reference policy (and for debugging)."""
    lines = ["可用工具：" + ", ".join(registry.names()),
             f"任务：{state.task}", "历史："]
    for step in state.steps:
        if step.tool:
            lines.append(f"- {step.tool} -> {step.observation or step.error}")
    return "\n".join(lines)


def reference_generator(prompt: str) -> str:
    """A tiny *non-model* generator: exercises parse/validate/retry offline."""
    task = prompt.split("任务：", 1)[-1].split("\n", 1)[0]
    if "天气" in task and "weather" in prompt:
        city = next((name for name in ("北京", "上海", "深圳") if name in task), "北京")
        return json.dumps({"thought": "查天气", "action": {
            "tool": "weather", "args": {"city": city}}}, ensure_ascii=False)
    match = re.search(r"\d+\s*[+\-*/%]\s*\d+", task)
    if match and "calculator" in prompt:
        return json.dumps({"thought": "计算", "action": {
            "tool": "calculator", "args": {"expression": match.group(0)}}},
            ensure_ascii=False)
    return json.dumps({"thought": "信息不足", "final": f"无法完成：{task}"},
                      ensure_ascii=False)


class ReferencePolicy:
    """Offline policy: reference_generator → parse_action → validated action.

    After one successful tool call it finishes with that observation, so the
    offline path exercises the full loop (call → observation → final).
    """

    def act(self, state: AgentState, registry: ToolRegistry) -> dict:
        observations = [step.observation for step in state.steps
                        if step.observation is not None]
        if observations:
            return {"thought": "已有结果", "final": observations[-1]}
        return parse_action(reference_generator(render_prompt(state, registry)), registry)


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


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="policy layer: offline reference or SiliconFlow")
    parser.add_argument("--offline", default=None, metavar="TASK",
                        help="run the deterministic reference policy (no key, no network)")
    parser.add_argument("--check", action="store_true", help="one live request with the API model")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    from agent_core import ReActLoop
    from tools import build_registry

    registry = build_registry()
    if args.offline:
        state = ReActLoop(ReferencePolicy(), registry).run(args.offline)
        print("\n".join(f"[{step.index}] {step.tool or 'final'} -> "
                        f"{step.observation if step.observation is not None else step.error}"
                        for step in state.steps))
        print("final:", state.final)
        return
    if args.check:
        policy = SiliconFlowPolicy(model=args.model)
        state = ReActLoop(policy, registry).run("计算 1+1")
        print(json.dumps({"final": state.final, "steps": len(state.steps),
                          "stats": policy.stats}, ensure_ascii=False, indent=2))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
