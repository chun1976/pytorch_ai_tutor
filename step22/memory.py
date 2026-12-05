#!/usr/bin/env python3
"""Step 22.4: three-tier memory with hindsight-style semantics (local implementation).

Borrowed from the memory-service contract (CONTRACTS.md / GLOSSARY.md):

  - MemorySession is an *ownership + lifecycle* scope, not a transcript;
  - categories are DIRECTIVE / FACT / EPISODE;
  - MemoryContext = {directives, facts, episodes, usage_hint, budget} where the
    budget is counted in **characters**, split by section;
  - every item carries provenance and an optional confidence;
  - ``used == 0`` with non-empty candidates is an invalid budget (explicit error).

Improved here (out of the service's scope): strength decay, forgetting,
consolidation, and the memory → knowledge promotion hook.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import math
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._~-]{22,128}$")
IDENTITY_RE = re.compile(r"^[a-z0-9._-]{1,64}$")

DIRECTIVE, FACT, EPISODE = "directive", "fact", "episode"
CATEGORIES = (DIRECTIVE, FACT, EPISODE)
CATEGORY_PRIORITY = {DIRECTIVE: 1.0, FACT: 0.8, EPISODE: 0.6}
USAGE_HINT = "Memory context assembled by the local memory service."


class MemoryStoreError(RuntimeError):
    pass


class InvalidIdentity(MemoryStoreError):
    pass


class SessionNotFound(MemoryStoreError):
    pass


class SessionClosed(MemoryStoreError):
    pass


class InvalidBudget(MemoryStoreError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in re.finditer(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        piece = match.group()
        tokens.add(piece)
        if not piece[0].isascii():
            tokens.update(piece[i:i + 2] for i in range(len(piece) - 1))
    return tokens


def _hash(content: str) -> str:
    return hashlib.sha1(" ".join(content.split()).lower().encode("utf-8")).hexdigest()


@dataclass
class MemoryItem:
    id: str
    category: str
    content: str
    source: str
    created_at: str
    provenance: dict = field(default_factory=dict)
    confidence: float | None = None
    strength: float = 1.0
    superseded_by: str | None = None
    support: int = 1


@dataclass
class MemoryContext:
    directives: list[dict]
    facts: list[dict]
    episodes: list[dict]
    usage_hint: str
    budget: dict

    def as_dict(self) -> dict:
        return {"directives": self.directives, "facts": self.facts,
                "episodes": self.episodes, "usage_hint": self.usage_hint,
                "budget": self.budget}


class MemoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, agent_id TEXT NOT NULL,
            status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            closed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY, bank_id TEXT NOT NULL, session_id TEXT NOT NULL,
            category TEXT NOT NULL, content TEXT NOT NULL, content_hash TEXT NOT NULL,
            source TEXT NOT NULL, created_at TEXT NOT NULL, provenance TEXT NOT NULL,
            confidence REAL, strength REAL NOT NULL DEFAULT 1.0, superseded_by TEXT,
            support INTEGER NOT NULL DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_bank ON memories(bank_id, category);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_dedupe ON memories(bank_id, content_hash);
        """)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(memories)")}
        if "support" not in columns:            # migration from the first schema
            self.db.execute("ALTER TABLE memories ADD COLUMN support INTEGER NOT NULL DEFAULT 1")
        self.db.commit()

    # -- sessions ----------------------------------------------------------
    @staticmethod
    def _check_identity(tenant_id: str, agent_id: str) -> None:
        for value in (tenant_id, agent_id):
            if not IDENTITY_RE.match(value or ""):
                raise InvalidIdentity(
                    "tenant_id/agent_id must match ^[a-z0-9._-]{1,64}$")

    def open_session(self, tenant_id: str, agent_id: str, session_id: str) -> dict:
        self._check_identity(tenant_id, agent_id)
        if not SESSION_ID_RE.match(session_id or ""):
            raise MemoryStoreError("session_id must be 22-128 chars of [A-Za-z0-9._~-]")
        row = self.db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        now = _now()
        if row is None:
            self.db.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,NULL)",
                (session_id, tenant_id, agent_id, "open", now, now))
            self.db.commit()
            return {"session_id": session_id, "tenant_id": tenant_id,
                    "agent_id": agent_id, "status": "open", "created_at": now}
        if row["tenant_id"] != tenant_id or row["agent_id"] != agent_id:
            raise InvalidIdentity("session belongs to a different identity")
        if row["status"] == "closed":
            raise SessionClosed("session is closed")
        return {"session_id": session_id, "tenant_id": tenant_id,
                "agent_id": agent_id, "status": "open", "created_at": row["created_at"]}

    def close_session(self, session_id: str, tenant_id: str, agent_id: str) -> dict:
        row = self._session(session_id, tenant_id, agent_id)
        if row["status"] == "closed":
            return {"session_id": session_id, "status": "closed"}
        now = _now()
        self.db.execute("UPDATE sessions SET status='closed', updated_at=?, closed_at=? "
                        "WHERE session_id=?", (now, now, session_id))
        self.db.commit()
        return {"session_id": session_id, "status": "closed", "closed_at": now}

    def _session(self, session_id: str, tenant_id: str, agent_id: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            raise SessionNotFound(f"unknown session: {session_id}")
        if row["tenant_id"] != tenant_id or row["agent_id"] != agent_id:
            raise InvalidIdentity("session belongs to a different identity")
        return row

    # -- writes ------------------------------------------------------------
    def remember(self, session_id: str, content: str, category: str = EPISODE,
                 provenance: dict | None = None, confidence: float | None = None,
                 tenant_id: str | None = None, agent_id: str | None = None) -> dict:
        content = (content or "").strip()
        if not content:
            raise MemoryStoreError("content must not be empty")
        if category not in CATEGORIES:
            raise MemoryStoreError(f"category must be one of {CATEGORIES}")
        if tenant_id and agent_id:
            session = self._session(session_id, tenant_id, agent_id)
        else:
            session = self.db.execute("SELECT * FROM sessions WHERE session_id=?",
                                      (session_id,)).fetchone()
            if session is None:
                raise SessionNotFound(f"unknown session: {session_id}")
        if session["status"] == "closed":
            raise SessionClosed("cannot write to a closed session")

        bank = f"{session['tenant_id']}:{session['agent_id']}"
        digest = _hash(content)
        existing = self.db.execute(
            "SELECT * FROM memories WHERE bank_id=? AND content_hash=?",
            (bank, digest)).fetchone()
        if existing:
            # Dedupe keeps one row but counts the observation: knowledge promotion
            # needs support counts, not duplicate rows.
            self.db.execute("UPDATE memories SET strength=MIN(2.0, strength+0.25), "
                            "support=support+1, session_id=? WHERE id=?",
                            (session_id, existing["id"]))
            self.db.commit()
            return {"id": existing["id"], "deduped": True, "category": existing["category"]}

        item_id = str(uuid.uuid4())
        self.db.execute(
            "INSERT INTO memories (id, bank_id, session_id, category, content, content_hash, "
            "source, created_at, provenance, confidence, strength, superseded_by) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL)",
            (item_id, bank, session_id, category, content, digest, "agent",
             _now(), json.dumps(provenance or {}, ensure_ascii=False), confidence, 1.0))
        self.db.commit()
        return {"id": item_id, "deduped": False, "category": category}

    # -- reads -------------------------------------------------------------
    def _all(self, bank: str) -> list[MemoryItem]:
        rows = self.db.execute(
            "SELECT * FROM memories WHERE bank_id=? AND superseded_by IS NULL", (bank,)
        ).fetchall()
        return [MemoryItem(
            id=row["id"], category=row["category"], content=row["content"],
            source=row["source"], created_at=row["created_at"],
            provenance=json.loads(row["provenance"]), confidence=row["confidence"],
            strength=row["strength"], superseded_by=row["superseded_by"],
            support=row["support"]) for row in rows]

    def recall(self, session_id: str, query: str, budget: int = 800) -> MemoryContext:
        session = self.db.execute("SELECT * FROM sessions WHERE session_id=?",
                                  (session_id,)).fetchone()
        if session is None:
            raise SessionNotFound(f"unknown session: {session_id}")
        bank = f"{session['tenant_id']}:{session['agent_id']}"
        query_tokens = _tokens(query)
        now = time.time()
        scored = []
        for item in self._all(bank):
            overlap = (len(query_tokens & _tokens(item.content)) /
                       max(1, len(query_tokens)))
            age_days = max(0.0, (now - _parse_ts(item.created_at)) / 86400)
            recency = math.exp(-age_days / 30.0)
            score = (0.6 * overlap + 0.2 * recency + 0.1 * min(1.0, item.strength) +
                     0.1 * CATEGORY_PRIORITY[item.category])
            if query_tokens and overlap == 0:
                score *= 0.2                      # keep but de-prioritise
            scored.append((score, item))
        scored.sort(key=lambda pair: -pair[0])

        candidates = [item for _, item in scored]
        sections = {DIRECTIVE: [], FACT: [], EPISODE: []}
        used = 0
        for item in candidates:
            if used + len(item.content) > budget:
                continue
            sections[item.category].append({
                "id": item.id, "content": item.content, "confidence": item.confidence,
                "provenance": item.provenance, "created_at": item.created_at,
            })
            used += len(item.content)
        if candidates and used == 0:
            raise InvalidBudget("budget too small: candidates exist but nothing fit")
        return MemoryContext(
            directives=sections[DIRECTIVE], facts=sections[FACT], episodes=sections[EPISODE],
            usage_hint=USAGE_HINT,
            budget={"requested": budget, "used": used,
                    "by_section": {key: sum(len(row["content"]) for row in rows)
                                   for key, rows in sections.items()}})

    def recall_text(self, query: str, budget: int = 800,
                    session_id: str | None = None) -> str:
        if session_id is None:
            row = self.db.execute("SELECT session_id FROM sessions ORDER BY created_at DESC "
                                  "LIMIT 1").fetchone()
            if row is None:
                return ""
            session_id = row["session_id"]
        context = self.recall(session_id, query, budget=budget)
        lines = []
        for label, rows in (("directive", context.directives), ("fact", context.facts),
                            ("episode", context.episodes)):
            lines += [f"[{label}] {row['content']}" for row in rows]
        return "\n".join(lines)

    # -- lifecycle ---------------------------------------------------------
    def decay(self, half_life_days: float = 30.0, min_strength: float = 0.2,
              now: float | None = None) -> dict:
        now = now or time.time()
        forgotten = 0
        for item in self._all_banks():
            if item.category == DIRECTIVE:
                continue
            age_days = max(0.0, (now - _parse_ts(item.created_at)) / 86400)
            strength = item.strength * math.exp(-age_days / half_life_days)
            if strength < min_strength:
                self.db.execute("DELETE FROM memories WHERE id=?", (item.id,))
                forgotten += 1
            else:
                self.db.execute("UPDATE memories SET strength=? WHERE id=?", (strength, item.id))
        self.db.commit()
        return {"forgotten": forgotten}

    def consolidate(self) -> dict:
        merged = 0
        for item in self._all_banks():
            duplicates = self.db.execute(
                "SELECT id FROM memories WHERE bank_id=(SELECT bank_id FROM memories WHERE id=?) "
                "AND content_hash=(SELECT content_hash FROM memories WHERE id=?) AND id<>?",
                (item.id, item.id, item.id)).fetchall()
            for duplicate in duplicates:
                self.db.execute("DELETE FROM memories WHERE id=?", (duplicate["id"],))
                merged += 1
        self.db.commit()
        return {"merged": merged}

    def _all_banks(self) -> list[MemoryItem]:
        rows = self.db.execute("SELECT * FROM memories").fetchall()
        return [MemoryItem(id=row["id"], category=row["category"], content=row["content"],
                           source=row["source"], created_at=row["created_at"],
                           provenance=json.loads(row["provenance"]),
                           confidence=row["confidence"], strength=row["strength"],
                           superseded_by=row["superseded_by"], support=row["support"])
                for row in rows]

    def stats(self) -> dict:
        rows = self.db.execute("SELECT category, COUNT(*) n FROM memories GROUP BY category")
        counts = {row["category"]: row["n"] for row in rows}
        return {"sessions": self.db.execute("SELECT COUNT(*) c FROM sessions").fetchone()["c"],
                "memories": sum(counts.values()), "by_category": counts}

    def export_episodes(self, min_strength: float = 0.0) -> list[dict]:
        rows = self.db.execute("SELECT * FROM memories WHERE category='episode' AND strength>=?",
                               (min_strength,)).fetchall()
        return [{"id": row["id"], "content": row["content"],
                 "provenance": json.loads(row["provenance"]),
                 "confidence": row["confidence"], "created_at": row["created_at"],
                 "support": row["support"]}
                for row in rows]

    def close(self) -> None:
        self.db.close()


def _parse_ts(value: str) -> float:
    try:
        return float(calendar.timegm(time.strptime(value, "%Y-%m-%dT%H:%M:%SZ")))
    except ValueError:
        return time.time()
