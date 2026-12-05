#!/usr/bin/env python3
"""Step 22.10: companion agent — profile, proactive suggestion, trust boundary.

The minimal honest version: the agent may *suggest*, but any action that changes
the user's state requires explicit consent. No claim of "long-term relationship";
just a persisted profile, a rule-based proactive hint with citations, and a gate.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class ProfileStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data: dict[str, dict] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def update(self, user_id: str, key: str, value, source: str = "user") -> dict:
        profile = self.data.setdefault(user_id, {})
        profile[key] = value
        profile["_updated_at"] = _now()
        profile.setdefault("_sources", {})[key] = source
        self.save()
        return {"user_id": user_id, "key": key, "value": value}

    def get(self, user_id: str, key: str, default=None):
        return self.data.get(user_id, {}).get(key, default)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")


class CompanionAgent:
    def __init__(self, profile: ProfileStore, memory=None, knowledge=None) -> None:
        self.profile = profile
        self.memory = memory
        self.knowledge = knowledge

    def suggest(self, user_id: str, context: str) -> dict:
        basis = []
        verbosity = self.profile.get(user_id, "verbosity")
        if verbosity:
            basis.append(f"profile.verbosity={verbosity}")
        if self.memory is not None:
            episode = self.memory.recall_text(context, budget=200)
            if episode:
                basis.append("memory: " + episode.splitlines()[0][:60])
        if self.knowledge is not None:
            facts = self.knowledge.search_text(context, top_k=1)
            if facts and "没有找到" not in facts:
                basis.append("knowledge: " + facts[:60])

        if not basis:
            suggestion = "暂时没有可主动建议的内容；需要我做什么吗？"
        elif verbosity == "concise":
            suggestion = "按你的偏好，我会用更短的答案；需要展开时告诉我。"
        else:
            suggestion = "我注意到相关资料，可以帮你整理一页要点。"

        return {"suggestion": suggestion, "basis": basis,
                "requires_consent": True,
                "context": context}

    def act(self, suggestion: dict, consent: bool) -> dict:
        if not consent:
            return {"applied": False, "reason": "需要用户明确同意"}
        return {"applied": True, "action": suggestion["suggestion"]}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
