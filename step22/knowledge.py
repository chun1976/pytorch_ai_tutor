#!/usr/bin/env python3
"""Step 22.5/22.7: knowledge base with confidence and conflict resolution.

Memories are observations; knowledge is what the agent is willing to reuse.
A fact here carries: subject / predicate / object / confidence / sources, and a
supersede chain. Conflicts never silently overwrite: the newer claim wins only
if its confidence exceeds the old one by a margin, otherwise it is recorded as a
rejected conflict.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Fact:
    subject: str
    predicate: str
    object: str
    confidence: float
    sources: list[str] = field(default_factory=list)
    created_at: str = ""
    status: str = "active"            # active | superseded | rejected
    superseded_by: str | None = None
    id: str = ""


class KnowledgeBase:
    def __init__(self, path: str | Path | None = None,
                 supersede_margin: float = 0.1) -> None:
        self.path = Path(path) if path else None
        self.supersede_margin = supersede_margin
        self.facts: list[Fact] = []
        if self.path and self.path.exists():
            self.load()

    # -- writes ------------------------------------------------------------
    def add_fact(self, subject: str, predicate: str, object: str,
                 confidence: float, source: str | None = None) -> dict:
        subject, predicate, object = subject.strip(), predicate.strip(), object.strip()
        if not subject or not object:
            return {"action": "invalid", "reason": "empty subject/object"}
        same = [fact for fact in self.facts
                if fact.status == "active" and fact.subject == subject
                and fact.predicate == predicate]
        source_list = [source] if source else []

        if not same:
            fact = Fact(subject=subject, predicate=predicate, object=object,
                        confidence=round(float(confidence), 4),
                        sources=source_list, created_at=_now(), id=str(uuid.uuid4()))
            self.facts.append(fact)
            self.save()
            return {"action": "added", "id": fact.id}

        current = max(same, key=lambda fact: fact.confidence)
        if current.object == object:
            current.sources = sorted(set(current.sources + source_list))
            current.confidence = round(max(current.confidence, float(confidence)), 4)
            self.save()
            return {"action": "merged", "id": current.id}

        if confidence > current.confidence + self.supersede_margin:
            current.status = "superseded"
            current.superseded_by = "pending"
            new_fact = Fact(subject=subject, predicate=predicate, object=object,
                            confidence=round(float(confidence), 4), sources=source_list,
                            created_at=_now(), id=str(uuid.uuid4()))
            current.superseded_by = new_fact.id
            self.facts.append(new_fact)
            self.save()
            return {"action": "superseded", "id": new_fact.id, "old_id": current.id}

        rejected = Fact(subject=subject, predicate=predicate, object=object,
                        confidence=round(float(confidence), 4), sources=source_list,
                        created_at=_now(), status="rejected", id=str(uuid.uuid4()))
        self.facts.append(rejected)
        self.save()
        return {"action": "conflict_rejected", "id": rejected.id, "kept": current.id}

    # -- reads -------------------------------------------------------------
    def active(self) -> list[Fact]:
        return [fact for fact in self.facts if fact.status == "active"]

    def lookup(self, subject: str, predicate: str | None = None) -> list[Fact]:
        return [fact for fact in self.active()
                if fact.subject == subject and (predicate is None or fact.predicate == predicate)]

    def search(self, query: str, top_k: int = 5) -> list[Fact]:
        from memory import _tokens
        query_tokens = _tokens(query)
        scored = []
        for fact in self.active():
            text_tokens = _tokens(f"{fact.subject} {fact.predicate} {fact.object}")
            overlap = len(query_tokens & text_tokens) / max(1, len(query_tokens))
            scored.append((overlap * fact.confidence, fact))
        scored.sort(key=lambda pair: -pair[0])
        return [fact for score, fact in scored[:top_k] if score > 0]

    def search_text(self, query: str, top_k: int = 5) -> str:
        facts = self.search(query, top_k=top_k)
        if not facts:
            return "没有找到相关事实"
        return "\n".join(
            f"[{fact.subject} {fact.predicate} {fact.object}] "
            f"confidence={fact.confidence:.2f} sources={len(fact.sources)}"
            for fact in facts)

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for fact in self.facts:
            counts[fact.status] = counts.get(fact.status, 0) + 1
        return {"total": len(self.facts), "by_status": counts}

    # -- persistence -------------------------------------------------------
    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([asdict(fact) for fact in self.facts],
                                        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def load(self) -> None:
        rows = json.loads(self.path.read_text(encoding="utf-8"))
        self.facts = [Fact(**row) for row in rows]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
