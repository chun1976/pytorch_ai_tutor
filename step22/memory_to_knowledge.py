#!/usr/bin/env python3
"""Step 22.5: trajectories → knowledge (extract, verify by support, promote).

Rules are deliberately explicit (no LLM required):

  "X 是/为/= Y"          → (X, is, Y)
  "calculator(E) = N"   → (E, equals, N)

A claim is promoted only if it appears in at least ``min_support`` distinct
episodes; confidence grows with support and is capped at 0.95. Conflicts go
through ``KnowledgeBase.add_fact`` (supersede only with a confidence margin).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from knowledge import KnowledgeBase
from memory import MemoryStore

HERE = Path(__file__).resolve().parent

PATTERNS = (
    (re.compile(r"(?P<s>[^\s，。；:：=]{2,24}(?:\s+[^\s，。；:：=]{1,16}){0,3})\s*(?:是|为|=)\s*"
                r"(?P<o>[^。；\n]{1,60})"), "is"),
    (re.compile(r"calculator\((?P<s>[^)]{1,40})\)\s*=\s*(?P<o>[-0-9.]+)"), "equals"),
)


def extract_candidates(episodes: list[dict]) -> list[dict]:
    candidates = []
    for episode in episodes:
        for pattern, predicate in PATTERNS:
            for match in pattern.finditer(episode["content"]):
                subject = match.group("s").strip()
                obj = match.group("o").strip().rstrip("。.,，")
                if not subject or not obj or subject == obj:
                    continue
                candidates.append({"subject": subject, "predicate": predicate,
                                   "object": obj, "episode_id": episode["id"],
                                   "support": episode.get("support", 1)})
    return candidates


def promote(store: MemoryStore, kb: KnowledgeBase, min_support: int = 2) -> dict:
    episodes = store.export_episodes()
    candidates = extract_candidates(episodes)

    grouped: dict[tuple[str, str, str], dict] = {}
    for candidate in candidates:
        key = (candidate["subject"], candidate["predicate"], candidate["object"])
        entry = grouped.setdefault(key, {"ids": set(), "support": 0})
        entry["ids"].add(candidate["episode_id"])
        entry["support"] += int(candidate["support"])

    stats = {"candidates": len(candidates), "distinct": len(grouped),
             "promoted": 0, "merged": 0, "conflicts": 0, "skipped": 0, "actions": []}
    for (subject, predicate, obj), entry in grouped.items():
        episode_ids, support = entry["ids"], entry["support"]
        if support < min_support:
            stats["skipped"] += 1
            continue
        confidence = min(0.95, 0.5 + 0.1 * support)
        action = kb.add_fact(subject, predicate, obj, confidence=confidence,
                             source=",".join(sorted(episode_ids)))
        stats["actions"].append({**action, "subject": subject, "predicate": predicate,
                                 "object": obj, "support": support})
        if action["action"] in ("added", "superseded"):
            stats["promoted"] += 1
        elif action["action"] == "merged":
            stats["merged"] += 1
        elif action["action"] == "conflict_rejected":
            stats["conflicts"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="promote episodes into knowledge")
    parser.add_argument("--db", default=str(HERE / "data" / "memory.db"))
    parser.add_argument("--kb", default=str(HERE / "data" / "knowledge.json"))
    parser.add_argument("--min-support", type=int, default=2)
    args = parser.parse_args()

    store = MemoryStore(args.db)
    kb = KnowledgeBase(args.kb)
    stats = promote(store, kb, min_support=args.min_support)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("knowledge:", kb.stats())
    store.close()


if __name__ == "__main__":
    main()
