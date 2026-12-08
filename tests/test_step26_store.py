#!/usr/bin/env python3
"""Step 26: durable memory — dedup, conflict, TTL and log replay."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_STEP26 = Path(__file__).parent.parent / "step26"
if str(_STEP26) not in sys.path:
    sys.path.insert(0, str(_STEP26))

from memory_store import MARGIN, MemoryStore  # noqa: E402


@pytest.fixture()
def store(tmp_path):
    return MemoryStore(tmp_path / "mem")


def test_write_requires_reason(store):
    with pytest.raises(ValueError):
        store.write(scope="user", kind="fact", content="likes tea", reason=" ")


def test_duplicate_content_merges_evidence(store):
    first = store.write(scope="user", kind="fact", content="likes tea", reason="stated")
    second = store.write(scope="user", kind="fact", content="Likes Tea ", reason="restated")
    assert first["id"] == second["id"]
    assert second["evidence"] == 2
    rows = store.db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    assert rows == 1


def test_same_content_different_scope_is_separate(store):
    a = store.write(scope="user", kind="fact", content="likes tea", reason="stated")
    b = store.write(scope="app", kind="fact", content="likes tea", reason="default")
    assert a["id"] != b["id"]


def test_supersede_below_margin_becomes_conflict(store):
    old = store.write(scope="user", kind="fact", content="lives in Beijing",
                      confidence=0.8, reason="stated")
    new = store.write(scope="user", kind="fact", content="lives in Shanghai",
                      confidence=0.8 + MARGIN / 2, supersedes=old["id"], reason="newer")
    assert new["status"] == "conflict"
    assert store.get(old["id"])["status"] == "active"     # old stays authoritative


def test_supersede_above_margin_wins(store):
    old = store.write(scope="user", kind="fact", content="lives in Beijing",
                      confidence=0.5, reason="stated")
    new = store.write(scope="user", kind="fact", content="lives in Shanghai",
                      confidence=0.9, supersedes=old["id"], reason="confirmed move")
    assert new["status"] == "active"
    assert store.get(old["id"])["status"] == "superseded"


def test_search_filters_scope_and_ranks_overlap(store):
    store.write(scope="user", kind="fact", content="prefers dark mode", reason="stated")
    store.write(scope="app", kind="fact", content="dark mode default is off", reason="config")
    hits = store.search("dark mode", scope="user")
    assert len(hits) == 1 and hits[0]["scope"] == "user"


def test_forget_archives_expired_items(store):
    item = store.write(scope="user", kind="fact", content="temporary", ttl_days=0,
                       reason="short lived")
    archived = store.forget(now_ts=9_999_999_999)
    assert archived >= 1
    assert store.get(item["id"])["status"] == "archived"
    assert store.search("temporary") == []          # archived is not retrieved


def test_rebuild_index_from_log(store):
    store.write(scope="user", kind="fact", content="one", reason="seed")
    old = store.write(scope="user", kind="fact", content="two", confidence=0.4, reason="seed")
    store.write(scope="user", kind="fact", content="three", confidence=0.9,
                supersedes=old["id"], reason="correction")
    before = store.db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    count = store.rebuild_index()
    after = store.db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    assert count == before == after
    assert store.get(old["id"])["status"] == "superseded"


def test_hybrid_search_finds_item(store):
    item = store.write(scope="user", kind="fact", content="prefers dark mode", reason="stated")
    hits = store.search_hybrid("dark mode")
    assert hits and hits[0]["id"] == item["id"]


def test_rebuild_index_rebuilds_vectors(store):
    item = store.write(scope="user", kind="fact", content="prefers dark mode", reason="stated")
    store.vectors.save()
    (store.root / "vectors.npz").unlink()
    store.rebuild_index()
    assert len(store.vectors) == 1
    assert store.search_vector("dark mode")[0]["id"] == item["id"]


def test_stopwords_do_not_create_matches(store):
    store.write(scope="user", kind="fact", content="the retriever uses rrf", reason="rq01")
    assert store.search("what is the") == []          # only stopwords: no match
