#!/usr/bin/env python3
"""Step 21.6: BM25 / dense / hybrid retrieval with RRF, heuristic rerank, MMR.

The reranker is a *transparent heuristic* (fusion score + query-token coverage),
not a trained cross-encoder — the README says so explicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bm25 import BM25, tokenize
from embed_index import project_query

HERE = Path(__file__).resolve().parent


class Retriever:
    def __init__(self, index_dir: Path) -> None:
        self.dir = Path(index_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.chunks = json.loads((self.dir / "chunks.json").read_text(encoding="utf-8"))
        self.ids = json.loads((self.dir / "ids.json").read_text(encoding="utf-8"))
        self.tokens = json.loads((self.dir / "tokens.json").read_text(encoding="utf-8"))
        self.vectors = np.load(self.dir / "vectors.npy")
        self.vt = np.load(self.dir / "vt.npy")
        self.idf = np.load(self.dir / "idf.npy")
        self.bm25 = BM25().fit(self.tokens)

    # -- individual retrievers -------------------------------------------
    def bm25_scores(self, query: str) -> np.ndarray:
        tokens = tokenize(query)
        return np.array([self.bm25.score(tokens, i) for i in range(len(self.chunks))])

    def dense_scores(self, query: str) -> np.ndarray:
        query_vector = project_query(query, self.vt, self.idf, self.meta["hash_dim"])
        return self.vectors @ query_vector

    # -- fusion -----------------------------------------------------------
    @staticmethod
    def rrf(rankings: list[list[int]], k: int = 60,
            weights: tuple[float, ...] | None = None) -> dict[int, float]:
        """Weighted Reciprocal Rank Fusion.

        Dense gets a higher weight (1.5 vs 1.0) because the LSA vectors capture
        paraphrase; BM25's low-ranked tail otherwise demotes good chunks.
        """
        weights = weights or tuple(1.0 for _ in rankings)
        scores: dict[int, float] = {}
        for ranking, weight in zip(rankings, weights):
            for rank, index in enumerate(ranking):
                scores[index] = scores.get(index, 0.0) + weight / (k + rank + 1)
        return scores

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5,
               bm25_k: int = 20, dense_k: int = 20, rrf_k: int = 60,
               rerank: bool = True, mmr_lambda: float = 0.0) -> list[dict]:
        bm25_ranking: list[int] = []
        dense_ranking: list[int] = []
        bm25 = self.bm25_scores(query)
        dense = self.dense_scores(query)

        if mode in ("bm25", "hybrid"):
            bm25_ranking = list(np.argsort(-bm25)[:bm25_k])
            bm25_ranking = [i for i in bm25_ranking if bm25[i] > 0]
        if mode in ("dense", "hybrid"):
            dense_ranking = list(np.argsort(-dense)[:dense_k])
            if mode == "dense":
                dense_ranking = [i for i in dense_ranking if dense[i] > 0]

        if mode == "bm25":
            candidate_order = bm25_ranking
            raw = {i: float(bm25[i]) for i in candidate_order}
        elif mode == "dense":
            candidate_order = dense_ranking
            raw = {i: float(dense[i]) for i in candidate_order}
        elif mode == "hybrid":
            fused = self.rrf([bm25_ranking, dense_ranking], k=rrf_k,
                             weights=(1.0, 1.5))
            candidate_order = sorted(fused, key=lambda i: -fused[i])
            raw = fused
        else:
            raise ValueError(f"unknown mode: {mode}")

        query_tokens = set(tokenize(query))
        if rerank:
            top = raw[candidate_order[0]] if candidate_order else 1.0
            rescored = {}
            for index in candidate_order:
                coverage = (len(query_tokens & set(self.tokens[index])) /
                            max(1, len(query_tokens)))
                rescored[index] = 0.65 * (raw[index] / (top or 1.0)) + 0.35 * coverage
            candidate_order = sorted(rescored, key=lambda i: -rescored[i])
            raw = rescored

        if mmr_lambda and candidate_order:
            candidate_order = self._mmr(candidate_order, raw, mmr_lambda, top_k)

        results = []
        for index in candidate_order[:top_k]:
            chunk = self.chunks[index]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "section": chunk["section"],
                "score": round(float(raw[index]), 6),
                "text": chunk["text"],
            })
        return results

    def _mmr(self, order: list[int], scores: dict[int, float], lam: float,
             top_k: int) -> list[int]:
        selected: list[int] = []
        remaining = list(order)
        while remaining and len(selected) < max(top_k, 1):
            best, best_value = None, -1e9
            for index in remaining:
                relevance = scores[index]
                if selected:
                    similarity = max(float(self.vectors[index] @ self.vectors[j])
                                     for j in selected)
                else:
                    similarity = 0.0
                value = lam * relevance - (1 - lam) * similarity
                if value > best_value:
                    best, best_value = index, value
            selected.append(best)
            remaining.remove(best)
        return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="query the RAG index")
    parser.add_argument("--index", default=str(HERE / "data" / "index"))
    parser.add_argument("--query", required=True)
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--mmr", type=float, default=0.0)
    args = parser.parse_args()

    retriever = Retriever(Path(args.index))
    results = retriever.search(args.query, args.mode, args.top_k,
                               rerank=args.rerank, mmr_lambda=args.mmr)
    for rank, item in enumerate(results, start=1):
        preview = " ".join(item["text"].split())[:120]
        print(f"[{rank}] {item['score']:.4f} {item['doc_id']} :: {item['section']}\n    {preview}")


if __name__ == "__main__":
    main()
