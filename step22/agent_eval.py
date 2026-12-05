#!/usr/bin/env python3
"""Step 22.11: evaluate the agent — scripted suite, memory ablation, knowledge promotion.

Scripted tasks run offline and are the CI baseline. ``--llm`` additionally runs
the same tool set with the SiliconFlow policy; that part needs a key and network.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from agent_core import ReActLoop, ScriptedPolicy, trajectory_text
from knowledge import KnowledgeBase
from memory import MemoryStore
from memory_to_knowledge import promote
from tools import build_registry

HERE = Path(__file__).resolve().parent

SCRIPTED_TASKS = [
    {"name": "calc_one_step",
     "task": "计算 (12+8)*3",
     "actions": [{"thought": "用计算器", "tool": "calculator",
                  "args": {"expression": "(12+8)*3"}},
                 {"thought": "完成", "final": "60"}],
     "expect": "60"},
    {"name": "weather_one_step",
     "task": "北京天气如何",
     "actions": [{"thought": "查天气", "tool": "weather", "args": {"city": "beijing"}},
                 {"thought": "完成", "final": "北京晴，18°C"}],
     "expect": "晴"},
    {"name": "calc_then_answer",
     "task": "先算 7*6，再给出结果",
     "actions": [{"thought": "先算乘法", "tool": "calculator", "args": {"expression": "7*6"}},
                 {"thought": "结果 42", "final": "42"}],
     "expect": "42"},
    {"name": "error_recovery",
     "task": "计算 9+1（第一次参数缺失，应能恢复）",
     "actions": [{"thought": "忘了参数", "tool": "calculator", "args": {}},
                 {"thought": "补上参数", "tool": "calculator", "args": {"expression": "9+1"}},
                 {"thought": "完成", "final": "10"}],
     "expect": "10"},
]


class ContextPolicy:
    """Answers from memory context if it contains a keyword; otherwise defaults."""

    def __init__(self, keyword: str, success_answer: str, fallback: str) -> None:
        self.keyword, self.success_answer, self.fallback = keyword, success_answer, fallback

    def act(self, state, registry):  # noqa: ANN001
        if self.keyword in state.memory_context:
            return {"thought": "记忆里有偏好", "final": self.success_answer}
        return {"thought": "没有相关记忆", "final": self.fallback}


def run_scripted() -> dict:
    registry = build_registry()
    rows = []
    for spec in SCRIPTED_TASKS:
        policy = ScriptedPolicy(spec["actions"])
        state = ReActLoop(policy, registry).run(spec["task"])
        success = spec["expect"] in (state.final or "")
        rows.append({"name": spec["name"], "success": success, "steps": len(state.steps),
                     "final": state.final})
    return {"suite": "scripted", "tasks": rows,
            "success_rate": round(sum(1 for r in rows if r["success"]) / len(rows), 4)}


def run_memory_ablation() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(Path(tmp) / "memory.db")
        session = "memory-ablation-2026-12-05-01"
        store.open_session("dev", "agent", session)
        store.remember(session, "用户偏好：回答保持简洁", category="directive")
        store.remember(session, "用户在做 DPO 对齐实验", category="fact")

        with_context = store.recall(session, "回答风格偏好")
        context_text = "\n".join(row["content"] for row in
                                 with_context.directives + with_context.facts)
        policy = ContextPolicy("简洁", "简洁回答：已记住", "普通回答")
        with_state = ReActLoop(policy, build_registry()).run(
            "我的回答风格偏好是什么", memory_context=context_text)
        without_state = ReActLoop(policy, build_registry()).run(
            "我的回答风格偏好是什么")

        store.close()
        return {
            "with_memory": {"success": "简洁" in (with_state.final or ""),
                            "final": with_state.final,
                            "budget": with_context.budget},
            "without_memory": {"success": "简洁" in (without_state.final or ""),
                               "final": without_state.final},
        }


def run_knowledge_promotion() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(Path(tmp) / "memory.db")
        session = "knowledge-promo-2026-12-05-01"
        store.open_session("dev", "agent", session)
        for _ in range(2):
            store.remember(session, "DPO 的 beta 是 0.1", category="episode")
            store.remember(session, "DPO 的 beta 是 0.5", category="episode")
        kb = KnowledgeBase(Path(tmp) / "knowledge.json")
        stats = promote(store, kb, min_support=2)
        active = kb.active()
        store.close()
        return {"promotion": stats, "active_facts": [
            {"subject": f.subject, "predicate": f.predicate, "object": f.object,
             "confidence": f.confidence} for f in active]}


def run_llm(tasks: int = 2) -> dict:
    from policy_llm import SiliconFlowPolicy

    policy = SiliconFlowPolicy()
    registry = build_registry()
    results = []
    for spec in SCRIPTED_TASKS[:tasks]:
        state = ReActLoop(policy, registry, max_steps=6).run(spec["task"])
        results.append({"name": spec["name"], "success": spec["expect"] in (state.final or ""),
                        "final": state.final, "steps": len(state.steps),
                        "trajectory": trajectory_text(state)})
    return {"suite": "llm", "model": policy.model, "tasks": results,
            "success_rate": round(sum(1 for r in results if r["success"]) / len(results), 4),
            "stats": policy.stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent evaluation")
    parser.add_argument("--out", default=str(HERE / "results" / "agent_eval.json"))
    parser.add_argument("--llm", action="store_true", help="also run the SiliconFlow policy")
    parser.add_argument("--llm-tasks", type=int, default=2)
    args = parser.parse_args()

    payload = {"scripted": run_scripted(),
               "memory_ablation": run_memory_ablation(),
               "knowledge": run_knowledge_promotion()}
    if args.llm:
        payload["llm"] = run_llm(args.llm_tasks)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"scripted success_rate: {payload['scripted']['success_rate']}")
    for row in payload["scripted"]["tasks"]:
        print(f"  {row['name']}: {row['success']} steps={row['steps']} final={row['final']}")
    memory = payload["memory_ablation"]
    print(f"memory: with={memory['with_memory']['success']} "
          f"without={memory['without_memory']['success']} budget={memory['with_memory']['budget']}")
    print(f"knowledge: promoted={payload['knowledge']['promotion']['promoted']} "
          f"active={payload['knowledge']['active_facts']}")
    if "llm" in payload:
        print(f"llm success_rate: {payload['llm']['success_rate']} "
              f"stats={payload['llm']['stats']}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
