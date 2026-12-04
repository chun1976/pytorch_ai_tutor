#!/usr/bin/env python3
"""Tests for Step 21: conversion, tagging, chunking, BM25, RRF/MMR, abstention, index versioning.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step21_rag.py -q
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP21 = _PROJECT_ROOT / "step21"
if str(_STEP21) not in sys.path:
    sys.path.insert(0, str(_STEP21))

from bm25 import BM25, tokenize  # noqa: E402
from chunk_docs import check_coverage, chunk_section, fence_spans, split_sections  # noqa: E402
from eval_rag import is_relevant  # noqa: E402
from rag_pipeline import abstain_score, best_sentence, build_prompt  # noqa: E402
from retriever import Retriever  # noqa: E402
from tag_docs import infer_tags, parse_front_matter, validate  # noqa: E402


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
def test_converters_keep_facts(tmp_path):
    sys.path.insert(0, str(_STEP21))
    import make_samples
    import prepare_docs

    make_samples.OUT = tmp_path / "samples"
    make_samples.main()
    for name in ("sample.md", "sample.html", "sample.docx", "sample.pptx", "sample.pdf"):
        text = prepare_docs.normalize(prepare_docs.convert(tmp_path / "samples" / name))
        assert "RRF fuses ranked lists" in text.replace("\n", " "), name
    html_md = prepare_docs.convert(tmp_path / "samples" / "sample.html")
    assert "| component | role |" in html_md or "component" in html_md
    docx_md = prepare_docs.convert(tmp_path / "samples" / "sample.docx")
    assert "bm25" in docx_md and "sparse retrieval" in docx_md


# ---------------------------------------------------------------------------
# Tagging
# ---------------------------------------------------------------------------
def test_front_matter_round_trip():
    meta, body = parse_front_matter("---\ntitle: T\ntags: [a, b]\n---\nbody")
    assert meta["title"] == "T" and meta["tags"] == ["a", "b"]
    assert body == "body"


def test_tag_inference_and_schema():
    tags = infer_tags("DPO", "dpo preference reward model " * 3)
    assert "dpo" in tags
    record = {"doc_id": "d", "title": "t", "source": "s", "format": "md",
              "tags": tags, "created_at": "2026-01-01", "path": "p", "chars": 3}
    assert validate(record) == []
    assert validate({**record, "tags": "nope"})


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def test_chunk_coverage_and_code_protection():
    text = "# H\n\n" + ("段落。" * 200) + "\n```python\n" + ("x = 1\n" * 80) + "```\n" + ("尾段。" * 100)
    fences = fence_spans(text)
    sections = split_sections(text)
    assert len(sections) == 1
    section = sections[0]
    spans = chunk_section(text, section["start"], section["end"], 300, 40, fences)
    assert check_coverage(text, spans, section["start"], section["end"])
    # No boundary may fall inside the fence.
    for _, end in spans[:-1]:
        assert not any(begin < end < stop for begin, stop in fences)


def test_headings_inside_fences_are_not_sections():
    text = "# real\n\n```\n# fake heading\n```\n\ntail"
    sections = split_sections(text)
    assert len(sections) == 1


# ---------------------------------------------------------------------------
# BM25 / RRF / MMR
# ---------------------------------------------------------------------------
def test_bm25_hand_computed_score():
    docs = [tokenize("alpha beta beta"), tokenize("gamma delta")]
    index = BM25().fit(docs)
    # idf(beta) = ln(1 + (2-1+0.5)/(1+0.5)) ; tf=2, dl=3, avg=2.5, b=0.75, k1=1.5
    expected = (_idf := __import__("math").log(1 + (2 - 1 + 0.5) / (1 + 0.5))) * 2 * 2.5 / (
        2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2.5))
    assert index.score(["beta"], 0) == pytest.approx(expected)


def test_tokenize_cjk_bigrams_and_ascii():
    tokens = tokenize("KV cache 显存")
    assert "kv" in tokens and "cache" in tokens
    assert "显" in tokens and "显存" in tokens


def test_rrf_prefers_agreement():
    fused = Retriever.rrf([[1, 2, 3], [2, 1, 4]], k=60)
    assert fused[1] > fused[3] and fused[2] > fused[3]


def test_mmr_reduces_redundancy():
    retriever = Retriever.__new__(Retriever)
    import numpy as np
    retriever.vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    order = retriever._mmr([0, 1, 2], {0: 1.0, 1: 1.0, 2: 0.9}, lam=0.5, top_k=2)
    assert order[0] == 0 and order[1] == 2       # duplicate of #0 is skipped


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class StubRetriever:
    def __init__(self, tokens):
        self.tokens = tokens


def test_abstain_prefers_unseen_terms():
    retriever = StubRetriever([["alpha", "beta"]])
    unsupported = [{"text": "gamma delta"}]
    supported = [{"text": "alpha beta"}]
    assert abstain_score("zeta eta", unsupported, retriever) > 0.5
    assert abstain_score("alpha", supported, retriever) < 0.4


def test_prompt_numbers_evidence_and_answer_cites():
    evidence = [{"text": "第一段证据。"}, {"text": "第二段证据。"}]
    prompt = build_prompt("问题？", evidence)
    assert "[1]" in prompt and "[2]" in prompt and "问题？" in prompt
    assert best_sentence("无关。目标句。", "目标") == "目标句。"


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def test_doc_level_relevance():
    assert is_relevant("step17__README.md", ["step17__"])
    assert not is_relevant("step16__README.md", ["step17__"])


# ---------------------------------------------------------------------------
# Index versioning / incremental (CLI-level, tiny corpus)
# ---------------------------------------------------------------------------
def test_incremental_drop_and_version(tmp_path):
    chunks = [
        {"chunk_id": "a::1", "doc_id": "a", "title": "A", "section": "s", "text": "alpha beta"},
        {"chunk_id": "b::1", "doc_id": "b", "title": "B", "section": "s", "text": "gamma delta"},
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(json.dumps(c) for c in chunks) + "\n")
    index = tmp_path / "index"
    subprocess.run([sys.executable, str(_STEP21 / "embed_index.py"), "--chunks", str(chunks_path),
                    "--out", str(index), "--dim", "8", "--hash-dim", "64",
                    "--cache", str(tmp_path / "cache.json")], check=True, capture_output=True)
    first = json.loads((index / "meta.json").read_text())
    subprocess.run([sys.executable, str(_STEP21 / "embed_index.py"), "--chunks", str(chunks_path),
                    "--out", str(index), "--dim", "8", "--hash-dim", "64",
                    "--cache", str(tmp_path / "cache.json"), "--drop-doc", "a"],
                   check=True, capture_output=True)
    second = json.loads((index / "meta.json").read_text())
    assert second["version"] == first["version"] + 1
    assert second["chunks"] == 1
    retriever = Retriever(index)
    assert all(result["doc_id"] != "a" for result in retriever.search("alpha", "bm25", 5))


# ---------------------------------------------------------------------------
# Learned reranker
# ---------------------------------------------------------------------------
from bm25 import tokenize as _tokenize  # noqa: E402
from rerank import (  # noqa: E402
    FEATURES,
    RerankModel,
    candidate_pool,
    features_for,
    rerank,
    train_reranker,
)


def _stub_retriever():
    retriever = Retriever.__new__(Retriever)
    retriever.chunks = [
        {"chunk_id": "a::1", "doc_id": "a", "title": "Alpha", "section": "Alpha",
         "chars": 40, "text": "alpha beta gamma"},
        {"chunk_id": "b::1", "doc_id": "b", "title": "Beta", "section": "Beta",
         "chars": 40, "text": "delta epsilon zeta"},
        {"chunk_id": "c::1", "doc_id": "c", "title": "Gamma", "section": "Gamma",
         "chars": 40, "text": "alpha delta"},
    ]
    retriever.tokens = [_tokenize(c["text"]) for c in retriever.chunks]
    retriever.bm25 = BM25().fit(retriever.tokens)
    retriever.bm25_scores = lambda q: __import__("numpy").array(
        [retriever.bm25.score(_tokenize(q), i) for i in range(len(retriever.chunks))])
    retriever.dense_scores = lambda q: __import__("numpy").array([0.5, 0.2, 0.4])
    return retriever


def test_features_have_expected_shape_and_ranges():
    retriever = _stub_retriever()
    bm25 = retriever.bm25_scores("alpha")
    dense = retriever.dense_scores("alpha")
    row = features_for(retriever, "alpha", 0, bm25, dense, retriever.bm25.idf)
    assert len(row) == len(FEATURES)
    assert 0.0 <= row[2] <= 1.0 and 0.0 <= row[3] <= 1.0 and 0.0 <= row[4] <= 1.0


def test_candidate_pool_is_unique_and_bounded():
    retriever = _stub_retriever()
    pool = candidate_pool(retriever, "alpha", size=2)
    assert len(pool) == len(set(pool)) == 2


def test_reorder_only_preserves_membership():
    retriever = _stub_retriever()
    candidates = candidate_pool(retriever, "alpha", size=3)
    model = RerankModel(__import__("numpy").zeros(len(FEATURES)),
                        __import__("numpy").ones(len(FEATURES)),
                        __import__("numpy").ones(len(FEATURES)), 0.0)
    results = rerank(retriever, "alpha", model, pool=3, top_k=3)
    assert {item["chunk_id"] for item in results} == {
        retriever.chunks[i]["chunk_id"] for i in candidates}


def test_train_reranker_separates_synthetic_pairs():
    import numpy as np
    rng = np.random.default_rng(0)
    positives = rng.normal(1.0, 0.2, size=(30, len(FEATURES)))
    negatives = rng.normal(-1.0, 0.2, size=(30, len(FEATURES)))
    rows = np.vstack([positives, negatives]).astype("float32")
    labels = np.array([1.0] * 30 + [0.0] * 30, dtype="float32")
    model = train_reranker(rows, labels, epochs=200)
    accuracy = float(((model.score(rows) > 0) == (labels > 0)).mean())
    assert accuracy > 0.95


# ---------------------------------------------------------------------------
# Controlled promotion probe
# ---------------------------------------------------------------------------
from probe_rerank import build_probe, evaluate as probe_evaluate  # noqa: E402


def test_probe_injects_relevant_chunk_at_requested_rank():
    import random
    retriever = _stub_retriever()
    rng = random.Random(0)
    candidates = build_probe(retriever, "alpha", ["b"], position=1, rng=rng, pool=3)
    # The stub has 3 chunks; removing the relevant one leaves 2 fillers.
    assert candidates[1] is not None
    assert retriever.chunks[candidates[1]]["doc_id"] == "b"
    assert len(candidates) == 2


def test_probe_baseline_promotion_is_zero_by_construction():
    import random
    retriever = _stub_retriever()
    items = []
    for position in (1, 2):
        rng = random.Random(position)
        items.append({"qid": str(position), "question": "alpha", "expected_docs": ["b"],
                      "candidates": build_probe(retriever, "alpha", ["b"], position, rng, pool=3)})
    # top_k=1: the injected chunk sits at rank 2, so the baseline cannot hit.
    baseline = probe_evaluate(retriever, None, items, top_k=1)
    assert baseline["promotion_rate"] == 0.0


# ---------------------------------------------------------------------------
# SciFact experiment helpers
# ---------------------------------------------------------------------------
from scifact_rerank import features, rank_metrics  # noqa: E402


def test_scifact_features_shape_and_coverage():
    row = features("alpha beta", {"alpha", "beta"}, {"alpha", "beta"}, 100, 3.0,
                   {"alpha": 1.0, "beta": 1.0})
    assert len(row) == 8
    assert row[1] == 1.0 and row[3] == 1.0


def test_rank_metrics_basic():
    qrels = {"q1": {"d1"}, "q2": {"d9"}}
    rankings = {"q1": ["d0", "d1"], "q2": ["d8", "d7", "d6", "d5", "d4", "d9"]}
    metrics = rank_metrics(rankings, qrels)
    assert metrics["recall@5"] == 0.5
    # MRR uses the full ranking (q2's relevant doc sits at rank 6).
    assert metrics["mrr"] == pytest.approx((1 / 2 + 1 / 6) / 2, abs=1e-4)
