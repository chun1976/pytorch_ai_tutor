#!/usr/bin/env python3
"""Step 26: offline embedder + rebuildable vector index, and its honest limits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_STEP26 = Path(__file__).parent.parent / "step26"
if str(_STEP26) not in sys.path:
    sys.path.insert(0, str(_STEP26))

from embed import cosine, embed  # noqa: E402
from vector_index import VectorIndex, rrf  # noqa: E402


def test_embedding_is_deterministic_and_normalised():
    a = embed("memory tool stores facts")
    b = embed("memory tool stores facts")
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5


def test_vector_search_finds_related_text(tmp_path):
    index = VectorIndex(tmp_path)
    index.add("m1", embed("memory tool stores facts in files"))
    index.add("m2", embed("weather in beijing is cold"))
    hits = index.search(embed("memory tool stores facts"), k=1)
    assert hits[0][0] == "m1"
    assert hits[0][1] > 0.5


def test_index_persists_and_reloads(tmp_path):
    index = VectorIndex(tmp_path)
    index.add("m1", embed("alpha beta gamma"))
    index.save()
    reloaded = VectorIndex(tmp_path)
    assert len(reloaded) == 1
    assert reloaded.search(embed("alpha beta gamma"))[0][0] == "m1"


def test_rrf_merges_rankings():
    merged = rrf([["a", "b", "c"], ["c", "a"]])
    assert merged[0] in ("a", "c")
    assert set(merged) == {"a", "b", "c"}


def test_offline_embedder_is_lexical_not_semantic():
    """Documented limitation: synonyms are NOT close without a real model."""
    score = cosine(embed("dark mode"), embed("night theme"))
    assert score < 0.3
