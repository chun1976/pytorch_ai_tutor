#!/usr/bin/env python3
"""Storage backends for agent memory: measure before choosing.

Compares four layouts at the same item count:

  files_only   one JSON file per item, queries scan the directory
  files_index  same files, SQLite index for lookup and tag filtering
  jsonl_index  one append-only log + SQLite index (offset/length)
  sqlite_only  content stored in the database

    python experiments/memstore_bench.py --n 2000
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
import string
import time
from pathlib import Path

TAGS = ["fact", "pref", "proc", "event", "note"]


def _text(rng: random.Random, n: int = 220) -> str:
    return "".join(rng.choice(string.ascii_lowercase + " ") for _ in range(n))


def make_items(n: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    return [{"id": f"m{i:07d}", "tag": rng.choice(TAGS),
             "ts": 1_700_000_000 + i, "content": _text(rng)} for i in range(n)]


class FilesOnly:
    name = "files_only"

    def __init__(self, root: Path):
        self.root = root
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)

    def insert(self, items):
        for item in items:
            (self.root / f"{item['id']}.json").write_text(json.dumps(item))

    def get(self, ids):
        for i in ids:
            json.loads((self.root / f"{i}.json").read_text())

    def query(self, tag, limit=10):
        hits = []
        for path in self.root.iterdir():
            item = json.loads(path.read_text())
            if item["tag"] == tag:
                hits.append(item)
        hits.sort(key=lambda x: -x["ts"])
        return hits[:limit]

    def update(self, items):
        for item in items:
            (self.root / f"{item['id']}.json").write_text(json.dumps(item))

    def size_mb(self):
        return sum(p.stat().st_size for p in self.root.iterdir()) / 1024 ** 2


class FilesIndex(FilesOnly):
    name = "files_index"

    def __init__(self, root: Path):
        super().__init__(root)
        self.db = sqlite3.connect(root / "index.db")
        self.db.execute("CREATE TABLE idx(id TEXT PRIMARY KEY, tag TEXT, ts INT, path TEXT)")
        self.db.execute("CREATE INDEX tag_ts ON idx(tag, ts DESC)")

    def insert(self, items):
        super().insert(items)
        self.db.executemany("INSERT INTO idx VALUES (?,?,?,?)",
                            [(i["id"], i["tag"], i["ts"], str(self.root / f"{i['id']}.json"))
                             for i in items])
        self.db.commit()

    def query(self, tag, limit=10):
        rows = self.db.execute(
            "SELECT path FROM idx WHERE tag=? ORDER BY ts DESC LIMIT ?", (tag, limit)).fetchall()
        return [json.loads(Path(p).read_text()) for (p,) in rows]


class JsonlIndex:
    name = "jsonl_index"

    def __init__(self, root: Path):
        self.root = root
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        self.log = root / "memory.jsonl"
        self.db = sqlite3.connect(root / "index.db")
        self.db.execute("CREATE TABLE idx(id TEXT PRIMARY KEY, tag TEXT, ts INT, off INT, ln INT)")
        self.db.execute("CREATE INDEX tag_ts ON idx(tag, ts DESC)")
        self._fh = self.log.open("ab")

    def insert(self, items):
        for item in items:
            payload = (json.dumps(item) + "\n").encode()
            off = self._fh.tell()
            self._fh.write(payload)
            self._fh.flush()
            self.db.execute("INSERT OR REPLACE INTO idx VALUES (?,?,?,?,?)",
                            (item["id"], item["tag"], item["ts"], off, len(payload)))
        self.db.commit()

    def get(self, ids):
        with self.log.open("rb") as handle:
            for i in ids:
                row = self.db.execute("SELECT off, ln FROM idx WHERE id=?", (i,)).fetchone()
                handle.seek(row[0])
                json.loads(handle.read(row[1]))

    def query(self, tag, limit=10):
        rows = self.db.execute(
            "SELECT off, ln FROM idx WHERE tag=? ORDER BY ts DESC LIMIT ?", (tag, limit)).fetchall()
        out = []
        with self.log.open("rb") as handle:
            for off, ln in rows:
                handle.seek(off)
                out.append(json.loads(handle.read(ln)))
        return out

    def update(self, items):
        self.insert(items)          # append-only: new version wins

    def size_mb(self):
        return sum(p.stat().st_size for p in self.root.iterdir()) / 1024 ** 2


class SqliteOnly:
    name = "sqlite_only"

    def __init__(self, root: Path):
        self.root = root
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        self.db = sqlite3.connect(root / "memory.db")
        self.db.execute("CREATE TABLE mem(id TEXT PRIMARY KEY, tag TEXT, ts INT, content TEXT)")
        self.db.execute("CREATE INDEX tag_ts ON mem(tag, ts DESC)")

    def insert(self, items):
        self.db.executemany("INSERT OR REPLACE INTO mem VALUES (?,?,?,?)",
                            [(i["id"], i["tag"], i["ts"], i["content"]) for i in items])
        self.db.commit()

    def get(self, ids):
        marks = ",".join("?" * len(ids))
        return self.db.execute(
            f"SELECT content FROM mem WHERE id IN ({marks})", ids).fetchall()

    def query(self, tag, limit=10):
        return self.db.execute(
            "SELECT id FROM mem WHERE tag=? ORDER BY ts DESC LIMIT ?", (tag, limit)).fetchall()

    def update(self, items):
        self.insert(items)

    def size_mb(self):
        return sum(p.stat().st_size for p in self.root.iterdir()) / 1024 ** 2


BACKENDS = {cls.name: cls for cls in (FilesOnly, FilesIndex, JsonlIndex, SqliteOnly)}


def run(name: str, items: list[dict], root: Path) -> dict:
    backend = BACKENDS[name](root / name)
    ids = [i["id"] for i in items]
    rng = random.Random(0)

    t0 = time.perf_counter(); backend.insert(items); insert_s = time.perf_counter() - t0
    sample = rng.sample(ids, min(500, len(ids)))
    t0 = time.perf_counter(); backend.get(sample); get_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    for _ in range(100):
        backend.query("fact")
    query_ms = (time.perf_counter() - t0) * 10
    updates = [dict(items[i], ts=items[i]["ts"] + 10_000) for i in rng.sample(range(len(items)), 200)]
    t0 = time.perf_counter(); backend.update(updates); update_ms = (time.perf_counter() - t0) * 1000
    return {"backend": name, "items": len(items), "insert_s": round(insert_s, 3),
            "get_500_ms": round(get_ms, 1), "query_avg_ms": round(query_ms, 2),
            "update_200_ms": round(update_ms, 1), "size_mb": round(backend.size_mb(), 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--out", default="experiments/memstore_bench.json")
    args = parser.parse_args()
    items = make_items(args.n)
    root = Path("/tmp/opencode/memstore")
    results = [run(name, items, root) for name in BACKENDS]
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{'backend':12s} {'insert s':>9s} {'get500 ms':>10s} {'query ms':>9s} {'update ms':>10s} {'MB':>7s}")
    for r in results:
        print(f"{r['backend']:12s} {r['insert_s']:>9.2f} {r['get_500_ms']:>10.1f} "
              f"{r['query_avg_ms']:>9.2f} {r['update_200_ms']:>10.1f} {r['size_mb']:>7.1f}")


if __name__ == "__main__":
    main()
