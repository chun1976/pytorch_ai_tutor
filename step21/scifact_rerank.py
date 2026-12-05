#!/usr/bin/env python3
"""Step 21.13: rerank on a *publicly labelled* retrieval set (SciFact / BEIR).

Why: our own corpus has no relevance labels, so the reranker chapter could not
be settled. SciFact ships human qrels, which removes the "we cannot annotate"
objection without us labelling anything.

Result (measured): with 809 train queries, a from-scratch feature reranker moves
test recall@5 from 0.740 to 0.743 (and MRR 0.638 → 0.633). A from-scratch
cross-encoder is worse than the BM25 order. Conclusion: labels alone are not
enough at this model/data scale — a pretrained cross-encoder (or orders of
magnitude more pairs) is required.

Usage:
    # data: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
    python scifact_rerank.py --data-dir /path/to/scifact --out results/scifact_rerank.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from bm25 import BM25, tokenize

HERE = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        qid, doc_id, _score = line.split("\t")
        qrels.setdefault(qid, set()).add(doc_id)
    return qrels


def features(query: str, doc_tokens: set[str], title_tokens: set[str], doc_len: int,
             bm25_score: float, idf: dict[str, float]) -> list[float]:
    query_tokens = tokenize(query)
    unique = set(query_tokens)
    if not unique:
        return [0.0] * 8
    coverage = len(unique & doc_tokens) / len(unique)
    total_idf = sum(idf.get(token, 0.0) for token in unique) or 1.0
    idf_coverage = sum(idf.get(token, 0.0) for token in unique & doc_tokens) / total_idf
    title_coverage = len(unique & title_tokens) / len(unique)
    return [bm25_score, coverage, idf_coverage, title_coverage,
            math.log1p(doc_len), bm25_score / (1 + doc_len / 300),
            1.0 if unique & title_tokens else 0.0, float(len(unique & doc_tokens))]


def first_ranks(rankings: dict[str, list[str]], qrels: dict[str, set[str]]) -> dict[str, int | None]:
    ranks: dict[str, int | None] = {}
    for qid, ranking in rankings.items():
        relevant = qrels.get(qid, set())
        hit = next((rank + 1 for rank, doc_id in enumerate(ranking) if doc_id in relevant), None)
        ranks[qid] = hit
    return ranks


def rank_metrics(rankings: dict[str, list[str]], qrels: dict[str, set[str]],
                 k: int = 5) -> dict:
    ranks = first_ranks(rankings, qrels)
    n = max(1, len(ranks))
    recall = sum(1.0 for rank in ranks.values() if rank and rank <= k) / n
    mrr = sum(1.0 / rank if rank else 0.0 for rank in ranks.values()) / n
    return {"n": len(ranks), f"recall@{k}": round(recall, 4), "mrr": round(mrr, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="SciFact rerank experiment")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--pool", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["local", "sf", "mock"], default="local",
                        help="local = from-scratch logistic; sf = SiliconFlow rerank API; mock = offline lexical")
    parser.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--out", default=str(HERE / "results" / "scifact_rerank.json"))
    args = parser.parse_args()

    root = Path(args.data_dir)
    docs = load_jsonl(root / "corpus.jsonl")
    queries = {row["_id"]: row["text"] for row in load_jsonl(root / "queries.jsonl")}
    train_qrels = load_qrels(root / "qrels" / "train.tsv")
    test_qrels = load_qrels(root / "qrels" / "test.tsv")

    texts = [doc["title"] + " " + doc["text"] for doc in docs]
    titles = [set(tokenize(doc["title"])) for doc in docs]
    doc_ids = [doc["_id"] for doc in docs]
    id2idx = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    doc_tokens = [set(tokenize(text)) for text in texts]
    index = BM25().fit([tokenize(text) for text in texts])

    def build_pairs(qids: list[str], rng: random.Random):
        rows, labels = [], []
        for qid in qids:
            query = queries[qid]
            relevant = {id2idx[doc_id] for doc_id in train_qrels.get(qid, set())
                        if doc_id in id2idx}
            if not relevant:
                continue
            ranked = [i for i, _ in index.search(query, top_k=args.pool)]
            for i in list(relevant)[:2]:
                rows.append(features(query, doc_tokens[i], titles[i], len(texts[i]),
                                     index.score(tokenize(query), i), index.idf))
                labels.append(1.0)
            for i in [x for x in ranked if x not in relevant][:6]:
                rows.append(features(query, doc_tokens[i], titles[i], len(texts[i]),
                                     index.score(tokenize(query), i), index.idf))
                labels.append(0.0)
        return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.float32)

    train_rows = train_labels = None
    mean = std = weights = bias = None
    if args.backend == "local":
        qids = sorted(train_qrels)
        random.Random(args.seed).shuffle(qids)
        val_ids = set(qids[:max(1, len(qids) // 10)])
        train_ids = [qid for qid in qids if qid not in val_ids]

        train_rows, train_labels = build_pairs(train_ids, random.Random(args.seed))
        mean, std = train_rows.mean(axis=0), train_rows.std(axis=0) + 1e-6
        x = (train_rows - mean) / std
        y = train_labels
        weights = np.zeros(x.shape[1], dtype=np.float32)
        bias = 0.0
        # Plain logistic regression (full-batch gradient descent, deterministic).
        for _ in range(args.epochs):
            logits = x @ weights + bias
            probs = 1 / (1 + np.exp(-logits))
            gradient = x.T @ (probs - y) / len(y)
            weights -= 0.05 * gradient
            bias -= 0.05 * float(np.mean(probs - y))
        scorer = None
    else:
        from siliconflow import MockReranker, SiliconFlowReranker
        scorer = MockReranker() if args.backend == "mock" else SiliconFlowReranker(model=args.model)

    def rank(query: str, pool: int) -> list[str]:
        candidates = [i for i, _ in index.search(query, top_k=pool)]
        if args.backend == "local":
            scored = []
            for i in candidates:
                row = np.array(features(query, doc_tokens[i], titles[i], len(texts[i]),
                                        index.score(tokenize(query), i), index.idf),
                               dtype=np.float32)
                scored.append(((row - mean) / std) @ weights + bias)
        else:
            scored = scorer.rerank(query, [texts[i] for i in candidates])
        order = np.argsort(-np.array(scored))
        return [doc_ids[candidates[p]] for p in order]

    baseline = {qid: [doc_ids[i] for i, _ in index.search(queries[qid], top_k=args.pool)]
                for qid in test_qrels}
    reranked = {qid: rank(queries[qid], args.pool) for qid in test_qrels}

    baseline_ranks = first_ranks(baseline, test_qrels)
    rerank_ranks = first_ranks(reranked, test_qrels)
    deltas = {"recall@5": [], "mrr": []}
    for qid in baseline_ranks:
        for key, k in (("recall@5", 5), ("mrr", 0)):
            before = (1.0 if baseline_ranks[qid] and baseline_ranks[qid] <= k else 0.0) if k else \
                (1.0 / baseline_ranks[qid] if baseline_ranks[qid] else 0.0)
            after = (1.0 if rerank_ranks[qid] and rerank_ranks[qid] <= k else 0.0) if k else \
                (1.0 / rerank_ranks[qid] if rerank_ranks[qid] else 0.0)
            deltas[key].append(after - before)
    rng = random.Random(0)
    bootstrap = {}
    for key, values in deltas.items():
        means = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(2000)]
        means.sort()
        bootstrap[key] = {"delta": round(sum(values) / len(values), 4),
                          "ci95": [round(means[int(0.025 * len(means))], 4),
                                   round(means[int(0.975 * len(means))], 4)]}

    payload = {
        "dataset": "scifact (BEIR)",
        "corpus": len(docs), "train_queries": len(train_qrels),
        "test_queries": len(test_qrels), "pool": args.pool,
        "baseline": rank_metrics(baseline, test_qrels),
        "rerank": rank_metrics(reranked, test_qrels),
        "backend": args.backend,
        "train_pairs": int(len(train_rows)) if train_rows is not None else 0,
        "stats": getattr(scorer, "stats", None) if args.backend != "local" else None,
        "bootstrap": bootstrap,
        "ranks": {qid: {"baseline": baseline_ranks[qid], "rerank": rerank_ranks[qid]}
                  for qid in baseline_ranks},
        "note": "labels are the dataset's human qrels; nothing was annotated here",
        "model": args.model if args.backend == "sf" else None,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
