#!/usr/bin/env python3
"""Tests for the SiliconFlow rerank client (no network, no key required).

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step21_siliconflow.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP21 = _PROJECT_ROOT / "step21"
if str(_STEP21) not in sys.path:
    sys.path.insert(0, str(_STEP21))

from siliconflow import MockReranker, SiliconFlowError, SiliconFlowReranker  # noqa: E402


def _ok_response(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    documents = payload["documents"]
    results = [{"index": i, "relevance_score": float(0.5 + i / 100)} for i in range(len(documents))]
    return httpx.Response(200, json={"results": results, "usage": {"total_tokens": 10 * len(documents)}})


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    with pytest.raises(SiliconFlowError, match="SILICONFLOW_API_KEY"):
        SiliconFlowReranker()


def test_rerank_maps_scores_back_to_input_order():
    reranker = SiliconFlowReranker(api_key="test", transport=httpx.MockTransport(_ok_response))
    scores = reranker.rerank("q", ["a", "b", "c"])
    assert scores == [0.5, 0.51, 0.52]
    assert reranker.stats["documents"] == 3
    assert reranker.stats["tokens"] == 30


def test_rerank_batches_large_inputs():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["documents"])
        return _ok_response(request)

    reranker = SiliconFlowReranker(api_key="test", batch_size=64,
                                   transport=httpx.MockTransport(handler))
    scores = reranker.rerank("q", [f"doc{i}" for i in range(130)])
    assert len(scores) == 130
    assert [len(batch) for batch in calls] == [64, 64, 2]
    assert reranker.stats["calls"] == 3


def test_retry_on_retryable_status():
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] < 3:
            return httpx.Response(503, text="busy")
        return _ok_response(request)

    reranker = SiliconFlowReranker(api_key="test", max_retries=3,
                                   transport=httpx.MockTransport(handler))
    assert reranker.rerank("q", ["a"]) == [0.5]
    assert state["calls"] == 3


def test_client_error_is_not_retried():
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        return httpx.Response(401, text="bad key")

    reranker = SiliconFlowReranker(api_key="test", max_retries=3,
                                   transport=httpx.MockTransport(handler))
    with pytest.raises(SiliconFlowError, match="HTTP 401"):
        reranker.rerank("q", ["a"])
    assert state["calls"] == 1


def test_empty_documents_makes_no_call():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("should not be called")

    reranker = SiliconFlowReranker(api_key="test", transport=httpx.MockTransport(handler))
    assert reranker.rerank("q", []) == []
    assert reranker.stats["calls"] == 0


def test_mock_reranker_is_deterministic_and_offline():
    reranker = MockReranker()
    first = reranker.rerank("reranking candidates", ["reranking reorders", "paris"])
    second = reranker.rerank("reranking candidates", ["reranking reorders", "paris"])
    assert first == second
    assert first[0] > first[1]
