#!/usr/bin/env python3
"""Step 26: durable memory with an auditable log and a fast index.

Layout (see docs/adr/0004):
  memory.jsonl  append-only truth; every write / supersede / archive is a line
  index.db      SQLite index, rebuildable from the log

Invariants:
  - a write without ``reason`` is rejected (auditability);
  - identical content in the same scope merges (evidence +1) instead of duplicating;
  - a supersede that does not clear the confidence margin becomes ``conflict``,
    and the old item stays authoritative;
  - expiry archives, never deletes.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from embed import embed
from vector_index import VectorIndex, rrf

SCOPES = ("user", "app", "agent")
KINDS = ("fact", "preference", "procedure")
STATUSES = ("active", "archived", "conflict", "superseded")
MARGIN = 0.1

SCHEMA = """
CREATE TABLE IF NOT EXISTS items(
  id TEXT PRIMARY KEY, scope TEXT, kind TEXT, content TEXT, evidence INT,
  confidence REAL, created_at TEXT, last_used TEXT, ttl_days INT,
  supersedes TEXT, status TEXT, reason TEXT, hash TEXT
);
CREATE INDEX IF NOT EXISTS scope_status ON items(scope, status);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _hash(scope: str, content: str) -> str:
    return hashlib.sha256(f"{scope}:{content.strip().lower()}".encode()).hexdigest()[:16]


_STOP = {"the", "is", "at", "in", "and", "of", "to", "a", "an", "for", "on", "with",
         "what", "which", "do", "does", "did", "i", "my", "me", "it", "this", "that",
         "are", "was", "were", "be", "by", "as", "or", "if", "then", "than", "so",
         "he", "she", "they", "we", "you", "not", "no", "yes", "per", "now"}


def _tokens(text: str) -> set[str]:
    return {tok for tok in text.lower().replace("/", " ").split()
            if (len(tok) > 1 or tok.isdigit()) and tok not in _STOP}


class MemoryStore:
    def __init__(self, root: Path | str, dim: int | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = self.root / "memory.jsonl"
        self.db = sqlite3.connect(self.root / "index.db")
        self.db.executescript(SCHEMA)
        self.db.commit()
        self.vectors = VectorIndex(self.root, dim=dim) if dim else VectorIndex(self.root)

    # ------------------------------------------------------------------ write
    def write(self, *, scope: str, kind: str, content: str, reason: str,
              evidence: int = 1, confidence: float = 0.6, ttl_days: int = 90,
              supersedes: str | None = None) -> dict:
        if not reason.strip():
            raise ValueError("reason is required: memory must explain itself")
        if scope not in SCOPES or kind not in KINDS:
            raise ValueError("invalid scope or kind")
        content = content.strip()
        digest = _hash(scope, content)

        existing = self.db.execute(
            "SELECT * FROM items WHERE scope=? AND hash=? AND status IN ('active','conflict')",
            (scope, digest)).fetchone()
        if existing:
            self._append({"op": "merge", "id": existing[0], "at": _now()})
            self.db.execute(
                "UPDATE items SET evidence=evidence+1, last_used=?, confidence=MAX(confidence, ?) "
                "WHERE id=?", (_now(), confidence, existing[0]))
            self.db.commit()
            return self.get(existing[0])

        status = "active"
        if supersedes:
            old = self.get(supersedes)
            if old is None:
                raise ValueError(f"cannot supersede missing id {supersedes}")
            if confidence - old["confidence"] < MARGIN:
                status = "conflict"
            else:
                self._set_status(old["id"], "superseded")
                self._append({"op": "supersede", "old": old["id"], "at": _now()})

        item = {
            "id": f"m_{digest}", "scope": scope, "kind": kind, "content": content,
            "evidence": evidence, "confidence": round(confidence, 3),
            "created_at": _now(), "last_used": _now(), "ttl_days": ttl_days,
            "supersedes": supersedes, "status": status, "reason": reason, "hash": digest,
        }
        self._append({"op": "write", "item": item, "at": _now()})
        self._upsert(item)
        self.vectors.add(item["id"], embed(content))
        self.vectors.save()
        return item

    # ------------------------------------------------------------------- read
    def get(self, item_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        return self._row(row) if row else None

    def search(self, query: str, *, scope: str | None = None,
               kind: str | None = None, limit: int = 5) -> list[dict]:
        sql = "SELECT * FROM items WHERE status='active'"
        params: list = []
        if scope:
            sql += " AND scope=?"; params.append(scope)
        if kind:
            sql += " AND kind=?"; params.append(kind)
        words = _tokens(query)
        if not words:                 # a query made only of stopwords matches nothing
            return []
        scored = []
        for row in self.db.execute(sql, params):
            item = self._row(row)
            overlap = len(words & _tokens(item["content"]))
            if words and not overlap:
                continue
            scored.append((overlap, item["evidence"], item["last_used"], item))
        scored.sort(key=lambda t: (-t[0], -t[1], t[2]), reverse=False)
        return [entry[3] for entry in scored[:limit]]

    # ---------------------------------------------------------------- maintain
    def forget(self, *, now_ts: float | None = None) -> int:
        now_ts = now_ts or time.time()
        archived = 0
        for row in self.db.execute("SELECT * FROM items WHERE status='active'"):
            item = self._row(row)
            created = time.mktime(time.strptime(item["created_at"], "%Y-%m-%dT%H:%M:%SZ"))
            if (now_ts - created) / 86400 > item["ttl_days"]:
                self._set_status(item["id"], "archived")
                self._append({"op": "archive", "id": item["id"], "at": _now()})
                archived += 1
        return archived

    def search_vector(self, query: str, *, scope: str | None = None,
                      kind: str | None = None, limit: int = 5) -> list[dict]:
        hits = self.vectors.search(embed(query), k=max(limit * 4, 20))
        out = []
        for item_id, _score in hits:
            item = self.get(item_id)
            if not item or item["status"] != "active":
                continue
            if scope and item["scope"] != scope:
                continue
            if kind and item["kind"] != kind:
                continue
            out.append(item)
            if len(out) >= limit:
                break
        return out

    def search_hybrid(self, query: str, *, scope: str | None = None,
                      kind: str | None = None, limit: int = 5) -> list[dict]:
        lexical = [item["id"] for item in self.search(query, scope=scope, kind=kind, limit=20)]
        vector = [item["id"] for item in self.search_vector(query, scope=scope, kind=kind, limit=20)]
        fused = rrf([lexical, vector])[:limit]
        return [item for item in (self.get(i) for i in fused) if item]

    def rebuild_index(self) -> int:
        """Drop the index and replay the log; returns the item count."""
        self.db.execute("DELETE FROM items")
        count = 0
        for line in self.log.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["op"] == "write":
                self._upsert(record["item"])
                count += 1
            elif record["op"] == "supersede":
                self.db.execute("UPDATE items SET status='superseded' WHERE id=?",
                                (record["old"],))
            elif record["op"] == "archive":
                self.db.execute("UPDATE items SET status='archived' WHERE id=?",
                                (record["id"],))
            elif record["op"] == "merge":
                self.db.execute("UPDATE items SET evidence=evidence+1 WHERE id=?",
                                (record["id"],))
        self.db.commit()
        self.vectors = VectorIndex(self.root, dim=self.vectors.dim)
        for row in self.db.execute("SELECT id, content FROM items"):
            self.vectors.add(row[0], embed(row[1]))
        self.vectors.save()
        return count

    # ------------------------------------------------------------------ intern
    def _append(self, record: dict) -> None:
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _upsert(self, item: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (item["id"], item["scope"], item["kind"], item["content"], item["evidence"],
             item["confidence"], item["created_at"], item["last_used"], item["ttl_days"],
             item["supersedes"], item["status"], item["reason"], item["hash"]))
        self.db.commit()

    def _set_status(self, item_id: str, status: str) -> None:
        self.db.execute("UPDATE items SET status=? WHERE id=?", (status, item_id))
        self.db.commit()

    @staticmethod
    def _row(row) -> dict:
        keys = ("id", "scope", "kind", "content", "evidence", "confidence",
                "created_at", "last_used", "ttl_days", "supersedes", "status", "reason", "hash")
        return dict(zip(keys, row))
