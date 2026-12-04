#!/usr/bin/env python3
"""Step 21.9: learned feature reranker (replaces the failed heuristic).

Training signal is synthetic and leakage-controlled:
  query  = a section heading
  positive = a chunk from that section
  negatives = random chunks + BM25 hard negatives for the same heading

The 10 QA questions are *never* used for training — they are the test set.
The model is a standardised logistic regression (torch), so every weight can be
inspected and the whole thing trains in seconds on CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from bm25 import tokenize
from retriever import Retriever

HERE = Path(__file__).resolve().parent
FEATURES = ("bm25", "dense", "coverage", "idf_coverage", "title_overlap",
            "log_chars", "bm25_rank", "dense_rank")


def _idf_map(retriever: Retriever) -> dict[str, float]:
    # BM25 idf is per token; reuse it for the weighted-coverage feature.
    return retriever.bm25.idf


def features_for(retriever: Retriever, query: str, index: int, bm25: np.ndarray,
                 dense: np.ndarray, idf: dict[str, float]) -> list[float]:
    query_tokens = tokenize(query)
    unique = set(query_tokens)
    chunk_tokens = set(retriever.tokens[index])
    coverage = len(unique & chunk_tokens) / max(1, len(unique))
    total_idf = sum(idf.get(token, 0.0) for token in unique) or 1.0
    idf_coverage = sum(idf.get(token, 0.0) for token in unique & chunk_tokens) / total_idf
    chunk = retriever.chunks[index]
    title_tokens = set(tokenize(chunk.get("section", "") + " " + chunk.get("title", "")))
    title_overlap = len(unique & title_tokens) / max(1, len(unique))
    bm25_rank = 1.0 / (1.0 + int((bm25 > bm25[index]).sum()))
    dense_rank = 1.0 / (1.0 + int((dense > dense[index]).sum()))
    return [
        float(bm25[index]),
        float(dense[index]),
        coverage,
        idf_coverage,
        title_overlap,
        math.log1p(chunk.get("chars", len(chunk["text"]))),
        bm25_rank,
        dense_rank,
    ]


def candidate_pool(retriever: Retriever, query: str, size: int = 20) -> list[int]:
    bm25 = retriever.bm25_scores(query)
    dense = retriever.dense_scores(query)
    fused = Retriever.rrf([list(np.argsort(-bm25)[:size]), list(np.argsort(-dense)[:size])],
                          k=60, weights=(1.0, 1.5))
    return sorted(fused, key=lambda i: -fused[i])[:size]


def build_training_pairs(retriever: Retriever, negatives: int = 4,
                         hard_negatives: int = 2, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = random.Random(seed)
    by_section: dict[str, list[int]] = {}
    for index, chunk in enumerate(retriever.chunks):
        by_section.setdefault(chunk["section"], []).append(index)

    rows, labels, queries = [], [], []
    for section, positives in by_section.items():
        query = section.split(" > ")[-1].strip()
        if len(query) < 6:
            continue
        bm25 = retriever.bm25_scores(query)
        dense = retriever.dense_scores(query)
        idf = _idf_map(retriever)
        positive = positives[0]
        rows.append(features_for(retriever, query, positive, bm25, dense, idf))
        labels.append(1.0)
        negatives_pool = [i for i in range(len(retriever.chunks)) if i not in positives]
        picked = rng.sample(negatives_pool, min(negatives, len(negatives_pool)))
        hard = [int(i) for i in np.argsort(-bm25)[:max(8, hard_negatives * 4)]
                if int(i) not in positives][:hard_negatives]
        for index in picked + hard:
            rows.append(features_for(retriever, query, index, bm25, dense, idf))
            labels.append(0.0)
        queries.append(query)
    return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.float32), queries


class RerankModel:
    def __init__(self, mean: np.ndarray, std: np.ndarray, weights: np.ndarray,
                 bias: float) -> None:
        self.mean, self.std = mean, std
        self.weights, self.bias = weights, bias

    def score(self, features: np.ndarray) -> np.ndarray:
        z = (features - self.mean) / self.std
        return z @ self.weights + self.bias

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "weights": self.weights.tolist(), "bias": float(self.bias),
                "features": list(FEATURES)}

    @classmethod
    def from_dict(cls, payload: dict) -> "RerankModel":
        return cls(np.array(payload["mean"], dtype=np.float32),
                   np.array(payload["std"], dtype=np.float32),
                   np.array(payload["weights"], dtype=np.float32),
                   float(payload["bias"]))


def train_reranker(rows: np.ndarray, labels: np.ndarray, epochs: int = 300,
                   lr: float = 0.1, seed: int = 0) -> RerankModel:
    torch.manual_seed(seed)
    mean = rows.mean(axis=0)
    std = rows.std(axis=0) + 1e-6
    x = torch.tensor((rows - mean) / std)
    y = torch.tensor(labels)
    weights = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([weights, bias], lr=lr, weight_decay=1e-3)
    for _ in range(epochs):
        logits = x @ weights + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return RerankModel(mean, std, weights.detach().numpy(), float(bias.detach()))


def rerank(retriever: Retriever, query: str, model: RerankModel, pool: int = 20,
           top_k: int = 5) -> list[dict]:
    candidates = candidate_pool(retriever, query, pool)
    bm25 = retriever.bm25_scores(query)
    dense = retriever.dense_scores(query)
    idf = _idf_map(retriever)
    rows = np.array([features_for(retriever, query, index, bm25, dense, idf)
                     for index in candidates], dtype=np.float32)
    scores = model.score(rows)
    results = []
    for position in np.argsort(-scores)[:top_k]:
        chunk = retriever.chunks[candidates[position]]
        results.append({"chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"],
                        "title": chunk["title"], "section": chunk["section"],
                        "score": float(scores[position]),
                        "text": chunk["text"]})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="train the learned reranker")
    parser.add_argument("--index", default=str(HERE / "data" / "index"))
    parser.add_argument("--out", default=str(HERE / "data" / "rerank_model.json"))
    args = parser.parse_args()

    retriever = Retriever(Path(args.index))
    rows, labels, queries = build_training_pairs(retriever)
    model = train_reranker(rows, labels)

    # QA (10 questions) is the test set; it is never used here. The reported
    # accuracy is *training* accuracy and is labelled as such.
    train_score = model.score(rows)
    accuracy = float(((train_score > 0) == (labels > 0)).mean())

    payload = {"model": model.to_dict(), "pairs": int(len(rows)),
               "positive_pairs": int(labels.sum()), "queries": len(queries),
               "train_accuracy": round(accuracy, 4)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[rerank] {len(rows)} pairs ({int(labels.sum())} positive), "
          f"train accuracy={accuracy:.3f} → {out}")


if __name__ == "__main__":
    main()
