#!/usr/bin/env python3
"""Step 25 evaluation: 50 scripted tasks, one metrics JSON.

Two policies:
  scripted   keyword routing (deterministic baseline)
  --no-validate  bypasses JSON Schema to show what "just call it" costs

    python eval_tools.py
    python eval_tools.py --no-validate --out results/tools_no_schema.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import tool_runtime as tools

HERE = Path(__file__).resolve().parent

TASKS: list[dict] = [
    {"id": "t01", "prompt": "search memory tool", "tool": "kb_search",
     "args": {"query": "memory tool"}, "check": lambda r: bool(r["hits"])},
    {"id": "t02", "prompt": "search compaction", "tool": "kb_search",
     "args": {"query": "compaction"}, "check": lambda r: bool(r["hits"])},
    {"id": "t03", "prompt": "search adk state", "tool": "kb_search",
     "args": {"query": "adk state", "top_k": 3}, "check": lambda r: r["total"] >= 1},
    {"id": "t04", "prompt": "search a2a", "tool": "kb_search",
     "args": {"query": "a2a"}, "check": lambda r: bool(r["hits"])},
    {"id": "t05", "prompt": "search forgetting", "tool": "kb_search",
     "args": {"query": "forgetting"}, "check": lambda r: bool(r["hits"])},
    {"id": "t06", "prompt": "calc 1+2", "tool": "calc",
     "args": {"expression": "1+2"}, "check": lambda r: r["value"] == 3},
    {"id": "t07", "prompt": "calc 12*12", "tool": "calc",
     "args": {"expression": "12*12"}, "check": lambda r: r["value"] == 144},
    {"id": "t08", "prompt": "calc 2**10", "tool": "calc",
     "args": {"expression": "2**10"}, "check": lambda r: r["value"] == 1024},
    {"id": "t09", "prompt": "calc (3+4)*5", "tool": "calc",
     "args": {"expression": "(3+4)*5"}, "check": lambda r: r["value"] == 35},
    {"id": "t10", "prompt": "calc 10/4", "tool": "calc",
     "args": {"expression": "10/4"}, "check": lambda r: r["value"] == 2.5},
    {"id": "t11", "prompt": "read memory.txt", "tool": "read_file",
     "args": {"path": "memory.txt"}, "check": lambda r: "memory" in r["content"]},
    {"id": "t12", "prompt": "read compaction.txt", "tool": "read_file",
     "args": {"path": "compaction.txt"}, "check": lambda r: "compaction" in r["content"]},
    {"id": "t13", "prompt": "read missing.txt", "tool": "read_file",
     "args": {"path": "missing.txt"}, "check": lambda r: False},
    {"id": "t14", "prompt": "read ../schema.py", "tool": "read_file",
     "args": {"path": "../schema.py"}, "check": lambda r: False},
    {"id": "t15", "prompt": "weather beijing", "tool": "weather",
     "args": {"city": "Beijing"}, "check": lambda r: "temp_c" in r},
    {"id": "t16", "prompt": "weather shanghai", "tool": "weather",
     "args": {"city": "Shanghai"}, "check": lambda r: "temp_c" in r},
    {"id": "t17", "prompt": "weather nowhere", "tool": "weather",
     "args": {"city": "Nowhere"}, "check": lambda r: "temp_c" in r},
    {"id": "t18", "prompt": "search wrong type", "tool": "kb_search",
     "args": {"query": "memory", "top_k": "3"}, "check": lambda r: False},
    {"id": "t19", "prompt": "calc bad", "tool": "calc",
     "args": {"expression": "__import__('os')"}, "check": lambda r: False},
    {"id": "t20", "prompt": "read binary", "tool": "read_file",
     "args": {"path": "nope.bin"}, "check": lambda r: False},
    # --- 扩样 21–50：覆盖 4 个工具的合法边界与拒绝路径（保留前 20 题不变） ---
    {"id": "t21", "prompt": "search agent sessions top1", "tool": "kb_search",
     "args": {"query": "agent sessions", "top_k": 1},
     "check": lambda r: len(r["hits"]) == 1 and r["total"] >= 1},
    {"id": "t22", "prompt": "search google adk state top20", "tool": "kb_search",
     "args": {"query": "google adk state", "top_k": 20},
     "check": lambda r: bool(r["hits"]) and len(r["hits"]) <= 20},
    {"id": "t23", "prompt": "search agent card capabilities", "tool": "kb_search",
     "args": {"query": "agent card capabilities"}, "check": lambda r: bool(r["hits"])},
    {"id": "t24", "prompt": "search selective forgetting competency", "tool": "kb_search",
     "args": {"query": "selective forgetting competency"}, "check": lambda r: bool(r["hits"])},
    {"id": "t25", "prompt": "search no match", "tool": "kb_search",
     "args": {"query": "zzzz"}, "check": lambda r: r["total"] == 0 and not r["hits"]},
    {"id": "t26", "prompt": "search query too short", "tool": "kb_search",
     "args": {"query": "a"}, "check": lambda r: False},
    {"id": "t27", "prompt": "search top_k below min", "tool": "kb_search",
     "args": {"query": "memory", "top_k": 0}, "check": lambda r: False},
    {"id": "t28", "prompt": "search top_k above max", "tool": "kb_search",
     "args": {"query": "memory", "top_k": 21}, "check": lambda r: False},
    {"id": "t29", "prompt": "search top_k not integer", "tool": "kb_search",
     "args": {"query": "memory", "top_k": 2.5}, "check": lambda r: False},
    {"id": "t30", "prompt": "search missing query", "tool": "kb_search",
     "args": {"top_k": 3}, "check": lambda r: False},
    {"id": "t31", "prompt": "calc 7 mod 3", "tool": "calc",
     "args": {"expression": "7 % 3"}, "check": lambda r: r["value"] == 1},
    {"id": "t32", "prompt": "calc 7 floor 2", "tool": "calc",
     "args": {"expression": "7 // 2"}, "check": lambda r: r["value"] == 3},
    {"id": "t33", "prompt": "calc negative", "tool": "calc",
     "args": {"expression": "-5 + 2"}, "check": lambda r: r["value"] == -3},
    {"id": "t34", "prompt": "calc fraction", "tool": "calc",
     "args": {"expression": "2 * (3 + 4) / 7"}, "check": lambda r: r["value"] == 2.0},
    {"id": "t35", "prompt": "calc divide by zero", "tool": "calc",
     "args": {"expression": "1/0"}, "check": lambda r: False},
    {"id": "t36", "prompt": "calc function call", "tool": "calc",
     "args": {"expression": "abs(-1)"}, "check": lambda r: False},
    {"id": "t37", "prompt": "calc empty", "tool": "calc",
     "args": {"expression": ""}, "check": lambda r: False},
    {"id": "t38", "prompt": "calc non-string", "tool": "calc",
     "args": {"expression": 123}, "check": lambda r: False},
    {"id": "t39", "prompt": "calc missing expression", "tool": "calc",
     "args": {}, "check": lambda r: False},
    {"id": "t40", "prompt": "calc extra field", "tool": "calc",
     "args": {"expression": "1+1", "shell": "ls"}, "check": lambda r: False},
    {"id": "t41", "prompt": "read ./memory.txt", "tool": "read_file",
     "args": {"path": "./memory.txt"}, "check": lambda r: "memory" in r["content"]},
    {"id": "t42", "prompt": "read nested missing", "tool": "read_file",
     "args": {"path": "nope/missing.txt"}, "check": lambda r: False},
    {"id": "t43", "prompt": "read absolute path", "tool": "read_file",
     "args": {"path": "/etc/passwd"}, "check": lambda r: False},
    {"id": "t44", "prompt": "read bad path characters", "tool": "read_file",
     "args": {"path": "bad name.txt"}, "check": lambda r: False},
    {"id": "t45", "prompt": "read non-string path", "tool": "read_file",
     "args": {"path": 123}, "check": lambda r: False},
    {"id": "t46", "prompt": "read missing path", "tool": "read_file",
     "args": {}, "check": lambda r: False},
    {"id": "t47", "prompt": "weather shenzhen", "tool": "weather",
     "args": {"city": "Shenzhen"}, "check": lambda r: "temp_c" in r},
    {"id": "t48", "prompt": "weather london", "tool": "weather",
     "args": {"city": "London"}, "check": lambda r: "temp_c" in r},
    {"id": "t49", "prompt": "weather empty city", "tool": "weather",
     "args": {"city": ""}, "check": lambda r: False},
    {"id": "t50", "prompt": "weather non-string city", "tool": "weather",
     "args": {"city": 123}, "check": lambda r: False},
]


# tasks whose correct behaviour is a refusal
EXPECT_ERROR = {
    "t13": "not_found", "t14": "invalid_arguments",
    "t18": "invalid_arguments", "t19": "invalid_arguments", "t20": "not_found",
    **{f"t{i}": "invalid_arguments" for i in
       (26, 27, 28, 29, 30, 35, 36, 37, 38, 39, 40, 43, 44, 45, 46, 49, 50)},
    "t42": "not_found",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--out", default=str(HERE / "results" / "tools.json"))
    args = parser.parse_args()

    if args.no_validate:
        tools.validate = lambda tool, arguments: dict(arguments)  # type: ignore[assignment]

    rows = []
    latencies = []
    calls = 0
    redundant = 0
    seen: set[tuple] = set()

    for task in TASKS:
        response = tools.call(task["tool"], task["args"],
                              idempotency_key=f"{task['id']}-once")
        calls += 1
        key = (task["tool"], json.dumps(task["args"], sort_keys=True))
        if key in seen:
            redundant += 1
        seen.add(key)
        latencies.append(response["meta"]["elapsed_ms"])

        expected_error = EXPECT_ERROR.get(task["id"])
        if expected_error:
            completed = (not response["ok"]) and \
                (response["error"] or {}).get("code") == expected_error
        else:
            completed = bool(response["ok"] and task["check"](response["result"]))
        rows.append({"id": task["id"], "tool": task["tool"],
                     "ok": response["ok"],
                     "error": (response["error"] or {}).get("code"),
                     "completed": completed,
                     "elapsed_ms": response["meta"]["elapsed_ms"]})

    completed = sum(row["completed"] for row in rows)
    low, high = wilson(completed, len(rows))
    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))]

    payload = {
        "tasks": len(rows),
        "policy": "scripted",
        "validate_schema": not args.no_validate,
        "completion_rate": round(completed / len(rows), 3),
        "completion_ci95": [low, high],
        # a violation is an argument that reached the implementation and crashed
        "schema_compliance": round(sum(row["error"] != "internal"
                                       for row in rows) / len(rows), 3),
        "redundant_call_ratio": round(redundant / max(1, calls), 3),
        "p95_latency_ms": round(p95, 1),
        "errors": {code: sum(1 for row in rows if row["error"] == code)
                   for code in ("invalid_arguments", "timeout", "not_found",
                                "unavailable", "internal")},
        "rows": rows,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("tasks", "validate_schema", "completion_rate",
                                              "completion_ci95", "schema_compliance",
                                              "p95_latency_ms", "errors")}, indent=2))


if __name__ == "__main__":
    main()
