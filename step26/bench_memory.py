#!/usr/bin/env python3
"""RQ-01: structured memory (supersede / scope / TTL) vs flat similarity recall.

Pre-registered in docs/research/RQ-01.md. Run once; report the interval.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from embed import cosine, embed
from memory_store import MemoryStore

HERE = Path(__file__).resolve().parent


def scenario_b() -> list[dict]:
    """30 independent facts for RQ-01b (none reused from RQ-01)."""
    facts = []
    for i in range(1, 31):
        item = {"id": f"b{i}", "initial": f"project {i} uses framework alpha{i}",
                "q": f"which framework does project {i} use?",
                "stale": f"alpha{i}", "current": f"alpha{i}", "update": None}
        if i <= 12:
            item["update"] = f"project {i} now uses framework beta{i}"
            item["current"] = f"beta{i}"
        elif i <= 24:
            pass
        elif i <= 28:
            item["expire"] = True
            item["current"] = "unknown"
        else:
            item["weak"] = True
            item["update"] = f"project {i} might use framework gamma{i}"
            item["current"] = f"alpha{i}"          # conflict keeps the old value
        facts.append(item)
    return facts


def scenario() -> list[dict]:
    """Ten facts; some are later updated, one expires, one conflicts weakly."""
    return [
        {"id": "theme", "initial": "prefers dark mode in the editor",
         "update": "prefers light mode in the editor now", "q": "which editor theme do I prefer?",
         "stale": "dark mode", "current": "light mode"},
        {"id": "city", "initial": "lives in Beijing and works remotely",
         "update": "lives in Shanghai and works remotely now", "q": "which city do I live in?",
         "stale": "Beijing", "current": "Shanghai"},
        {"id": "meeting", "initial": "dislikes meetings before 10am",
         "update": None, "q": "when do I dislike meetings?",
         "stale": None, "current": "before 10am"},
        {"id": "db", "initial": "the staging database resets every Monday",
         "update": "the staging database resets on Wednesday now", "q": "when does staging reset?",
         "stale": "Monday", "current": "Wednesday"},
        {"id": "deploy", "initial": "deploys happen on Fridays after 3pm",
         "update": None, "q": "when do deploys happen?",
         "stale": None, "current": "Fridays"},
        {"id": "tool", "initial": "the retriever uses reciprocal rank fusion",
         "update": None, "q": "what does the retriever use?",
         "stale": None, "current": "reciprocal rank fusion"},
        {"id": "quota", "initial": "kaggle provides 30 gpu hours per week",
         "update": None, "q": "how many gpu hours per week?",
         "stale": None, "current": "30"},
        {"id": "temp", "initial": "the office is kept at 22 degrees",
         "update": None, "q": "what temperature is the office kept at?",
         "stale": None, "current": "22", "expire": True},
        {"id": "lang", "initial": "prefers python for scripting",
         "update": None, "q": "which language do I prefer for scripting?",
         "stale": None, "current": "python"},
        {"id": "theme2", "initial": "uses a blue accent colour in slides",
         "update": None, "q": "which accent colour do I use in slides?",
         "stale": None, "current": "blue"},
    ]


class FlatStore:
    """Append-only similarity recall: no status, no supersede, no TTL."""

    def __init__(self):
        self.items: list[tuple[str, list[float]]] = []

    def write(self, text: str) -> None:
        self.items.append((text, embed(text).tolist()))

    def query(self, question: str) -> str:
        if not self.items:
            return "unknown"
        vector = embed(question)
        best = max(self.items, key=lambda item: float(cosine(vector, np.array(item[1]))))
        return best[0]


def bootstrap_ci(a: list[int], b: list[int], rounds: int = 2000) -> tuple[float, float, float]:
    rng = random.Random(42)
    n = len(a)
    diffs = []
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    mean = sum(b[i] - a[i] for i in range(n)) / n
    return round(mean, 3), round(diffs[int(0.025 * rounds)], 3), round(diffs[int(0.975 * rounds)], 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "results" / "rq01.json"))
    parser.add_argument("--set", choices=("rq01", "rq01b"), default="rq01")
    args = parser.parse_args()

    root = Path("/tmp/opencode/rq01_mem")
    if root.exists():
        for path in root.iterdir():
            path.unlink()
    structured = MemoryStore(root)
    flat = FlatStore()

    ids = {}
    facts = scenario_b() if args.set == "rq01b" else scenario()
    for fact in facts:
        ttl = 0 if fact.get("expire") else 90
        ids[fact["id"]] = structured.write(
            scope="user", kind="fact", content=fact["initial"],
            confidence=0.6, ttl_days=ttl, reason="RQ-01 initial")["id"]
        flat.write(fact["initial"])
        if fact["update"]:
            confidence = 0.65 if fact.get("weak") else 0.9
            structured.write(scope="user", kind="fact", content=fact["update"],
                             confidence=confidence, supersedes=ids[fact["id"]],
                             reason="RQ-01 update")
            flat.write(fact["update"])
    # only the zero-TTL fact may expire
    structured.forget(now_ts=time.time() + 86_400)

    rows = []
    s_hits, f_hits = [], []
    facts = scenario_b() if args.set == "rq01b" else scenario()
    for fact in facts:
        expected = fact["current"]
        if fact.get("expire"):
            expected = "unknown"
        # hold retrieval constant: both arms use embedding similarity,
        # the only difference is whether superseded/expired entries are eligible
        s_top = structured.search_hybrid(fact["q"], limit=1)
        s_answer = s_top[0]["content"] if s_top else "unknown"
        f_answer = flat.query(fact["q"])
        s_ok = int(expected == "unknown" and s_answer == "unknown" or expected in s_answer)
        f_ok = int(expected == "unknown" and f_answer == "unknown" or expected in f_answer)
        s_hits.append(s_ok); f_hits.append(f_ok)
        rows.append({"id": fact["id"], "expected": expected,
                     "structured": s_answer, "flat": f_answer,
                     "structured_ok": s_ok, "flat_ok": f_ok})

    mean, low, high = bootstrap_ci(f_hits, s_hits)
    payload = {
        "rq": "RQ-01",
        "questions": len(rows),
        "structured_accuracy": round(sum(s_hits) / len(rows), 3),
        "flat_accuracy": round(sum(f_hits) / len(rows), 3),
        "delta": {"mean": mean, "ci95": [low, high]},
        "verdict": "confirmed" if low > 0 else ("refuted" if high < 0 else "inconclusive"),
        "rows": rows,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("structured_accuracy", "flat_accuracy",
                                              "delta", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
