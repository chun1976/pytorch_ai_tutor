#!/usr/bin/env python3
"""Step 29 report: four acceptance criteria, no hand-waving."""
from __future__ import annotations

import json
from pathlib import Path


def write_report(out: Path, payload: dict, gate: dict | None = None) -> dict:
    arms = payload.get("arms", {})
    delta = payload.get("delta_both_vs_baseline", {})
    rollback = payload.get("rollback", {})
    if gate is None:
        state_path = out / "state.json"
        gate = json.loads(state_path.read_text())["stages"].get("prepare", {}).get("skills_gate", {}) \
            if state_path.exists() else {}
    calls = payload.get("calls_delta", {})

    criteria = {
        "completion_lift": bool(delta.get("ci95", [0, 0])[0] > 0),
        "cost_not_worse_20pct": calls.get("ci95", [0, 0])[1] <= 0.2 * max(1.0, arms.get("baseline", {}).get("calls", 1)),
        "one_accepted_one_rejected": bool(gate.get("accepted")) and bool(gate.get("rejected")),
        "rollback_returns": bool(rollback.get("delta_vs_baseline", {}).get("ci95", [1, 1])[0] <= 0),
    }
    lines = ["# Step 29 Capstone II 报告", "",
             "## 1. 四条验收", "", "| 判据 | 通过 |", "|---|---|"]
    for name, ok in criteria.items():
        lines.append(f"| {name} | {'✅' if ok else '❌'} |")

    lines += ["", "## 2. 四臂完成率", "", "| 臂 | 完成率 | 分组 | 调用/任务 | p95 ms |",
              "|---|---|---|---|---|"]
    for name, arm in arms.items():
        lines.append(f"| {name} | {arm.get('completion')} | {arm.get('by_group')} | "
                     f"{arm.get('calls')} | {arm.get('p95_ms')} |")

    lines += ["", "## 3. 关键差值", "",
              f"- both − baseline 完成率：{delta.get('mean')}（95% CI {delta.get('ci95')}）",
              f"- 调用数差值：{calls.get('mean')}（95% CI {calls.get('ci95')}）",
              f"- 回滚后 completion：{rollback.get('completion')}，"
              f"相对基线差值 CI {rollback.get('delta_vs_baseline', {}).get('ci95')}",
              f"- 技能门禁：accepted={gate.get('accepted')} / rejected={gate.get('rejected')}",
              "", "## 4. 说明", "",
              "- 基线 = 同模型、同工具、无技能无记忆；差值只归因于技能与记忆。",
              "- 任务集为脚本构造（10 记忆 / 10 技能 / 20 两者），提升幅度由构造决定，"
              "结论限定为“系统级验收通过”，不外推到真实分布。"]

    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(
        {"criteria": criteria, "arms": arms, "delta": delta, "calls": calls,
         "rollback": rollback}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"criteria": criteria, "report": str(out / "report.md"),
            "passed": all(criteria.values())}
