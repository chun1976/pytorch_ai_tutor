#!/usr/bin/env python3
"""E5: structured memory under multiple scopes (fixed 30 questions).

Pre-registered in docs/research/E5-multiscope.md. Run once; report the interval.
Arms:
  structured_scoped    status/TTL + scope filter (the system under test)
  structured_unscoped  status/TTL only (isolates the value of scope filtering)
  flat                 append-only similarity recall, no scope/status/TTL
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from bench_memory import FlatStore, bootstrap_ci
from memory_store import MemoryStore

HERE = Path(__file__).resolve().parent
SCOPES = ("user", "app", "agent")


def scenarios() -> list[dict]:
    """30 fixed facts: 12 updated / 12 stable / 4 expired / 2 weak conflicts."""
    facts: list[dict] = []
    for scope_idx, scope in enumerate(SCOPES):
        base = scope_idx * 10
        for offset in range(1, 11):
            i = base + offset
            item = {
                "id": f"e5-{i}",
                "scope": scope,
                "initial": f"project {i} uses framework alpha{i}",
                "q": f"which framework does project {i} use?",
                "update": None,
                "current": f"alpha{i}",
            }
            if offset <= 4:                       # updated
                item["update"] = f"project {i} now uses framework beta{i}"
                item["current"] = f"beta{i}"
            elif offset <= 8:                     # stable
                pass
            elif scope == "user":                 # user: 2 expired
                item["expire"] = True
                item["current"] = "unknown"
            elif offset == 9:                     # each remaining scope: 1 expired
                item["expire"] = True
                item["current"] = "unknown"
            else:                                 # offset 10: 1 weak conflict
                item["weak"] = True
                item["update"] = f"project {i} might use framework gamma{i}"
                item["current"] = f"alpha{i}"
            facts.append(item)
    return facts


def decoys_for(fact: dict) -> list[tuple[str, str]]:
    """Same template, different answer, placed in the other two scopes."""
    i = fact["id"].split("-")[1]
    others = [scope for scope in SCOPES if scope != fact["scope"]]
    return [
        (others[0], f"project {i} uses framework delta{i}"),
        (others[1], f"project {i} uses framework epsilon{i}"),
    ]


def answer_ok(expected: str, answer: str) -> int:
    if expected == "unknown":
        return int(answer == "unknown")
    return int(expected in answer.split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "results" / "e5_multiscope.json"))
    args = parser.parse_args()

    root = Path("/tmp/opencode/e5_mem")
    if root.exists():
        for path in root.iterdir():
            path.unlink()
    structured = MemoryStore(root)
    flat = FlatStore()
    ids: dict[str, str] = {}

    facts = scenarios()
    for fact in facts:
        ttl = 0 if fact.get("expire") else 90
        item = structured.write(
            scope=fact["scope"], kind="fact", content=fact["initial"],
            confidence=0.6, ttl_days=ttl, reason="E5 initial")
        ids[fact["id"]] = item["id"]
        flat.write(fact["initial"])
        for decoy_scope, decoy_text in decoys_for(fact):
            structured.write(scope=decoy_scope, kind="fact", content=decoy_text,
                             confidence=0.6, ttl_days=90, reason="E5 cross-scope decoy")
            flat.write(decoy_text)
        if fact["update"]:
            confidence = 0.65 if fact.get("weak") else 0.9
            structured.write(scope=fact["scope"], kind="fact", content=fact["update"],
                             confidence=confidence, supersedes=ids[fact["id"]],
                             reason="E5 update")
            flat.write(fact["update"])
    # only zero-TTL facts may expire
    structured.forget(now_ts=time.time() + 86_400)

    rows = []
    hits = {"structured_scoped": [], "structured_unscoped": [], "flat": []}
    conflict = {name: [] for name in hits}
    per_scope = {scope: {name: [] for name in hits} for scope in SCOPES}
    for fact in facts:
        expected = fact["current"]
        scoped_top = structured.search_hybrid(fact["q"], scope=fact["scope"], limit=1)
        unscoped_top = structured.search_hybrid(fact["q"], limit=1)
        answers = {
            "structured_scoped": scoped_top[0]["content"] if scoped_top else "unknown",
            "structured_unscoped": unscoped_top[0]["content"] if unscoped_top else "unknown",
            "flat": flat.query(fact["q"]),
        }
        scores = {name: answer_ok(expected, answer) for name, answer in answers.items()}
        for name, score in scores.items():
            hits[name].append(score)
            per_scope[fact["scope"]][name].append(score)
            if fact.get("weak"):
                conflict[name].append(score)
        rows.append({"id": fact["id"], "scope": fact["scope"], "expected": expected,
                     **answers, **{f"{name}_ok": score for name, score in scores.items()}})

    def verdict(ci: tuple[float, float, float]) -> str:
        _, low, high = ci
        if low > 0:
            return "confirmed"
        if high < 0:
            return "refuted"
        return "inconclusive"

    h1 = bootstrap_ci(hits["flat"], hits["structured_scoped"])
    h2 = bootstrap_ci(hits["structured_unscoped"], hits["structured_scoped"])

    payload = {
        "experiment": "E5",
        "questions": len(rows),
        "corpus_targets": len(facts),
        "corpus_decoys": 2 * len(facts),
        "accuracy": {name: round(sum(values) / len(values), 3)
                     for name, values in hits.items()},
        "by_scope": {scope: {name: round(sum(values) / len(values), 3)
                             for name, values in arms.items()}
                     for scope, arms in per_scope.items()},
        "conflict_repair": {name: {"correct": sum(values), "total": len(values)}
                            for name, values in conflict.items()},
        "structured_scoped_minus_flat": {"mean": h1[0], "ci95": [h1[1], h1[2]]},
        "structured_scoped_minus_unscoped": {"mean": h2[0], "ci95": [h2[1], h2[2]]},
        "verdict": {"H1_scoped_vs_flat": verdict(h1), "H2_scoped_vs_unscoped": verdict(h2)},
        "rows": rows,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in (
        "accuracy", "by_scope", "conflict_repair",
        "structured_scoped_minus_flat", "structured_scoped_minus_unscoped", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
