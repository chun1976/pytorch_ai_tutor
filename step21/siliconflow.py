#!/usr/bin/env python3
"""Step 21.14: SiliconFlow rerank client (bge-reranker-v2-m3).

Design goals:
  - one dependency (httpx), OpenAI-style endpoint POST /v1/rerank
  - batching + retry, so a 300-query evaluation does not trip rate limits
  - a deterministic `MockReranker` for offline tests and for CI without a key
  - `--check` for a one-request smoke test with latency

The API key is read from SILICONFLOW_API_KEY; never hard-code it.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Any

import httpx

DEFAULT_BASE = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
RETRY_STATUS = {429, 500, 502, 503, 504}


class SiliconFlowError(RuntimeError):
    pass


class SiliconFlowReranker:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        max_retries: int = 4,
        batch_size: int = 64,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("SILICONFLOW_API_KEY", "")
        if not self.api_key:
            raise SiliconFlowError(
                "SILICONFLOW_API_KEY is not set "
                "(create a key at https://cloud.siliconflow.cn/account/ak)"
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = batch_size
        self.client = httpx.Client(timeout=timeout, transport=transport)
        self.max_retries = max_retries
        self.stats: dict[str, Any] = {"calls": 0, "documents": 0,
                                      "latency_s": 0.0, "tokens": 0}

    # -- public API --------------------------------------------------------
    def rerank(self, query: str, documents: list[str],
               top_n: int | None = None) -> list[float]:
        """Return one score per input document, in the original order."""
        if not documents:
            return []
        scores = [0.0] * len(documents)
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start:start + self.batch_size]
            payload = {
                "model": self.model,
                "query": query,
                "documents": batch,
                "top_n": top_n or len(batch),
                "return_documents": False,
            }
            data = self._post("/rerank", payload)
            for item in data.get("results", []):
                index = int(item["index"])
                scores[start + index] = float(item["relevance_score"])
            self.stats["documents"] += len(batch)
            self.stats["tokens"] += int(data.get("usage", {}).get("total_tokens", 0) or 0)
        return scores

    def check(self) -> dict:
        started = time.perf_counter()
        scores = self.rerank("What is reranking?",
                             ["Reranking reorders retrieved candidates.",
                              "The capital of France is Paris."])
        return {"model": self.model, "scores": scores,
                "latency_s": round(time.perf_counter() - started, 3),
                "stats": self.stats}

    # -- internals ---------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}
        delay = 0.5
        last_error = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = self.client.post(url, headers=headers, json=payload)
                self.stats["latency_s"] += time.perf_counter() - started
                self.stats["calls"] += 1
                if response.status_code == 200:
                    return response.json()
                last_error = SiliconFlowError(
                    f"HTTP {response.status_code}: {response.text[:200]}")
                if response.status_code not in RETRY_STATUS:
                    raise last_error
            except httpx.HTTPError as exc:      # network / timeout
                last_error = exc
            if attempt < self.max_retries:
                time.sleep(delay + random.random() * 0.2)
                delay *= 2
        raise SiliconFlowError(f"rerank failed after {self.max_retries + 1} attempts: {last_error}")


class MockReranker:
    """Deterministic lexical scorer: no network, no key, same interface."""

    stats = {"calls": 0, "documents": 0, "latency_s": 0.0, "tokens": 0}
    model = "mock-lexical"

    def rerank(self, query: str, documents: list[str], top_n: int | None = None) -> list[float]:
        from bm25 import tokenize

        query_tokens = set(tokenize(query))
        scores = []
        for document in documents:
            tokens = set(tokenize(document))
            scores.append(len(query_tokens & tokens) / max(1, len(query_tokens)))
        self.stats["calls"] += 1
        self.stats["documents"] += len(documents)
        return scores

    def check(self) -> dict:
        return {"model": self.model, "scores": self.rerank("rerank", ["reranking", "paris"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="SiliconFlow rerank smoke test")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mock", action="store_true", help="run without a key/network")
    parser.add_argument("--query", default="What is reranking?")
    parser.add_argument("--documents", nargs="+",
                        default=["Reranking reorders retrieved candidates.",
                                 "The capital of France is Paris."])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    reranker = MockReranker() if args.mock else SiliconFlowReranker(model=args.model)
    if not args.check:
        scores = reranker.rerank(args.query, args.documents)
        print(json.dumps({"model": reranker.model,
                          "scores": [round(s, 4) for s in scores],
                          "stats": reranker.stats}, ensure_ascii=False, indent=2))
        return
    print(json.dumps(reranker.check(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
