#!/usr/bin/env python3
"""Tests for Step 22: agent loop, tools, memory, knowledge, CoT, LLM policy.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step22_agent.py -q
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import httpx
import pytest

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP22 = _PROJECT_ROOT / "step22"
if str(_STEP22) not in sys.path:
    sys.path.insert(0, str(_STEP22))

from agent_core import (  # noqa: E402
    AgentError,
    ReActLoop,
    ScriptedPolicy,
    ToolRegistry,
    ToolSpec,
    ToolArgumentError,
)
from cot import majority_vote, self_consistency  # noqa: E402
from knowledge import KnowledgeBase  # noqa: E402
from memory import (  # noqa: E402
    InvalidBudget,
    InvalidIdentity,
    MemoryStore,
    SessionClosed,
    USAGE_HINT,
)
from memory_to_knowledge import extract_candidates, promote  # noqa: E402
from policy_llm import SiliconFlowPolicy, extract_json, validate_action  # noqa: E402
from tools import build_registry, calculator  # noqa: E402

SID = "test-session-2026-12-05-01"


# ---------------------------------------------------------------------------
# Tools + loop
# ---------------------------------------------------------------------------
def test_calculator_safe_and_correct():
    assert calculator("(12+8)*3") == "60"
    assert calculator("7/2") == "3.5"
    with pytest.raises(Exception):
        calculator("__import__('os').system('echo hi')")
    with pytest.raises(Exception):
        calculator("x + 1")


def test_registry_rejects_unknown_and_bad_args():
    registry = build_registry()
    with pytest.raises(AgentError):
        registry.execute("nope", {})
    with pytest.raises(ToolArgumentError):
        registry.execute("calculator", {})
    with pytest.raises(ToolArgumentError):
        registry.execute("calculator", {"expression": "1", "extra": 2})


def test_loop_stops_on_final_and_counts_steps():
    registry = build_registry()
    policy = ScriptedPolicy([{"thought": "t", "tool": "calculator",
                              "args": {"expression": "1+1"}},
                             {"thought": "done", "final": "2"}])
    state = ReActLoop(policy, registry).run("calc")
    assert state.final == "2" and len(state.steps) == 2
    assert state.steps[0].observation == "2"


def test_loop_recovers_from_tool_error():
    registry = build_registry()
    policy = ScriptedPolicy([{"tool": "calculator", "args": {}},
                             {"tool": "calculator", "args": {"expression": "2*3"}},
                             {"final": "6"}])
    state = ReActLoop(policy, registry).run("calc")
    assert state.final == "6"
    assert state.steps[0].error and state.steps[1].observation == "6"


def test_loop_stops_after_repeated_errors():
    registry = build_registry()
    policy = ScriptedPolicy([{"tool": "calculator", "args": {}} for _ in range(5)])
    state = ReActLoop(policy, registry, max_consecutive_errors=2).run("calc")
    assert state.final.startswith("failed:")
    assert len(state.steps) == 2


# ---------------------------------------------------------------------------
# Memory (hindsight-style semantics)
# ---------------------------------------------------------------------------
def _store(tmp: Path) -> MemoryStore:
    return MemoryStore(tmp / "memory.db")


def test_memory_session_validation_and_lifecycle(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(Exception):
        store.open_session("dev", "agent", "short")
    store.open_session("dev", "agent", SID)
    with pytest.raises(InvalidIdentity):
        store.open_session("other", "agent", SID)
    store.remember(SID, "hello", category="fact")
    store.close_session(SID, "dev", "agent")
    with pytest.raises(SessionClosed):
        store.remember(SID, "after close", category="fact")
    store.close()


def test_memory_dedupe_counts_support(tmp_path):
    store = _store(tmp_path)
    store.open_session("dev", "agent", SID)
    first = store.remember(SID, "beta 是 0.1", category="episode")
    second = store.remember(SID, "beta 是 0.1", category="episode")
    assert first["id"] == second["id"] and second["deduped"] is True
    episodes = store.export_episodes()
    assert episodes[0]["support"] == 2
    store.close()


def test_memory_budget_and_usage_hint(tmp_path):
    store = _store(tmp_path)
    store.open_session("dev", "agent", SID)
    store.remember(SID, "用户偏好简洁回答", category="directive")
    store.remember(SID, "DPO 的 beta 控制偏离", category="fact")
    context = store.recall(SID, "回答偏好", budget=800)
    assert context.usage_hint == USAGE_HINT
    assert context.budget["used"] <= 800
    assert sum(context.budget["by_section"].values()) == context.budget["used"]
    with pytest.raises(InvalidBudget):
        store.recall(SID, "回答偏好", budget=0)
    store.close()


def test_memory_decay_forgets_weak_episodes(tmp_path):
    store = _store(tmp_path)
    store.open_session("dev", "agent", SID)
    store.remember(SID, "一条很老的经历", category="episode")
    store.db.execute("UPDATE memories SET created_at='2000-01-01T00:00:00Z', strength=0.3")
    store.db.commit()
    report = store.decay(half_life_days=1, min_strength=0.2)
    assert report["forgotten"] == 1
    store.close()


# ---------------------------------------------------------------------------
# Knowledge
# ---------------------------------------------------------------------------
def test_knowledge_supersede_and_reject():
    kb = KnowledgeBase()
    assert kb.add_fact("beta", "is", "0.1", 0.7)["action"] == "added"
    assert kb.add_fact("beta", "is", "0.1", 0.8)["action"] == "merged"
    assert kb.add_fact("beta", "is", "0.5", 1.0)["action"] == "superseded"
    assert [f.object for f in kb.active()] == ["0.5"]
    assert kb.add_fact("beta", "is", "0.2", 0.75)["action"] == "conflict_rejected"
    assert [f.object for f in kb.active()] == ["0.5"]


def test_promotion_requires_support_and_counts_dedupe(tmp_path):
    store = _store(tmp_path)
    store.open_session("dev", "agent", SID)
    for _ in range(2):
        store.remember(SID, "beta 是 0.1", category="episode")
    kb = KnowledgeBase()
    stats = promote(store, kb, min_support=2)
    assert stats["promoted"] == 1 and kb.active()[0].object == "0.1"
    store.close()


def test_extract_candidates_ignores_noise():
    rows = extract_candidates([{"id": "e1", "content": "今天天气不错，没有事实"}])
    assert rows == []


# ---------------------------------------------------------------------------
# CoT + LLM policy
# ---------------------------------------------------------------------------
def test_self_consistency_majority_and_agreement():
    answers = iter(["42", "42", "41", "42", "41"])
    report = self_consistency(lambda task: next(answers), "q", samples=5)
    assert report["answer"] == "42" and report["votes"] == 3
    assert report["agreement"] == pytest.approx(0.6)


def test_extract_json_handles_code_fences_and_text():
    assert extract_json('text\n```json\n{"final": "ok"}\n```')["final"] == "ok"
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_validate_action_rejects_unknown_tool():
    registry = build_registry()
    with pytest.raises(ValueError):
        validate_action({"tool": "rm_rf", "args": {}}, registry)
    assert validate_action({"final": 42}, registry)["final"] == "42"


def test_llm_policy_retries_on_invalid_json():
    responses = iter(['not json', '{"thought": "t", "final": "ok"}'])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"content": next(responses)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    policy = SiliconFlowPolicy(api_key="test", transport=httpx.MockTransport(handler))
    from agent_core import AgentState
    action = policy.act(AgentState(task="x"), build_registry())
    assert action["final"] == "ok"
    assert policy.stats["retries"] == 1 and policy.stats["calls"] == 2


# ---------------------------------------------------------------------------
# Composition / continuous development / companion
# ---------------------------------------------------------------------------
from agent_compose import PlannerExecutor, SubAgent, as_tool  # noqa: E402
from companion import CompanionAgent, ProfileStore  # noqa: E402
from continuous_dev import VersionRegistry  # noqa: E402


def test_agent_as_tool_hides_inner_steps():
    inner = SubAgent(name="calc_agent", description="做算术",
                     policy=ScriptedPolicy([{"tool": "calculator",
                                             "args": {"expression": "6*7"}},
                                            {"final": "42"}]),
                     registry=build_registry())
    parent = build_registry()
    parent.register(as_tool(inner))
    state = ReActLoop(ScriptedPolicy([{"tool": "calc_agent", "args": {"task": "算 6*7"}},
                                      {"final": "42"}]), parent).run("算 6*7")
    assert state.final == "42" and state.steps[0].observation == "42"


def test_planner_executor_runs_subtasks_in_order():
    planner = PlannerExecutor(planner=lambda task: ["第一步", "第二步"],
                              executor=lambda subtask: f"done:{subtask}")
    result = planner.run("任务")
    assert [row["result"] for row in result["subtasks"]] == ["done:第一步", "done:第二步"]
    assert result["final"] == "done:第二步"


def test_version_gate_accept_reject_and_rollback(tmp_path):
    registry = VersionRegistry(tmp_path / "versions.json")
    registry.register("v1", {"success_rate": 0.8})
    assert registry.gate("v1")["accepted"] is True
    registry.register("v2", {"success_rate": 0.7})
    assert registry.gate("v2")["accepted"] is False
    registry.register("v3", {"success_rate": 0.85})
    assert registry.gate("v3")["accepted"] is True
    assert registry.rollback("v1")["current"] == "v1"


def test_companion_requires_consent_and_cites_basis(tmp_path):
    profile = ProfileStore(tmp_path / "profile.json")
    profile.update("u1", "verbosity", "concise")
    companion = CompanionAgent(profile)
    suggestion = companion.suggest("u1", "解释 DPO")
    assert suggestion["requires_consent"] is True
    assert any("verbosity=concise" in item for item in suggestion["basis"])
    assert companion.act(suggestion, consent=False)["applied"] is False
    assert companion.act(suggestion, consent=True)["applied"] is True


# ---------------------------------------------------------------------------
# Policy parsing hardening (absorbed from the policy_agent draft)
# ---------------------------------------------------------------------------
from policy_llm import ReferencePolicy, load_lenient, parse_action  # noqa: E402


def test_parse_action_accepts_single_quotes():
    registry = build_registry()
    action = parse_action("{'thought': 't', 'final': 'ok'}", registry)
    assert action["final"] == "ok"


def test_parse_action_accepts_function_calling_aliases():
    registry = build_registry()
    a = parse_action('{"action": {"name": "calculator", "arguments": {"expression": "1+1"}}}',
                     registry)
    assert a["tool"] == "calculator" and a["args"] == {"expression": "1+1"}
    b = parse_action('{"tool_call": {"tool": "weather", "args": {"city": "北京"}}}', registry)
    assert b["tool"] == "weather"


def test_parse_action_rejects_final_plus_tool():
    registry = build_registry()
    with pytest.raises(ValueError):
        parse_action('{"final": "x", "tool": "calculator", "args": {}}', registry)


def test_reference_policy_runs_offline():
    registry = build_registry()
    state = ReActLoop(ReferencePolicy(), registry).run("计算 7*6")
    assert state.final == "42" and state.steps[0].tool == "calculator"
    weather = ReActLoop(ReferencePolicy(), registry).run("北京天气如何")
    assert "晴" in weather.final


def test_load_lenient_rejects_array_root():
    with pytest.raises(ValueError):
        load_lenient("[1, 2]")
