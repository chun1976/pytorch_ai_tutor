#!/usr/bin/env python3
"""Step 21.11: controlled probe — can the reranker promote a low-ranked chunk?

The QA set now has recall@5 = 1.0, so a reranker cannot improve recall there;
it can only reorder. To measure the *promotion* capability independently of
retrieval quality, this probe builds a candidate list where the relevant chunk
is deliberately placed at rank 6..20 and asks whether the reranker brings it
into the top 5.

This is a controlled experiment, not an end-to-end gain: baseline recall on the
probe is 0 by construction.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from rerank import RerankModel, candidate_pool, features_for
from retriever import Retriever

HERE = Path(__file__).resolve().parent


def relevant_indexes(retriever: Retriever, prefixes: list[str]) -> list[int]:
    return [i for i, chunk in enumerate(retriever.chunks)
            if any(chunk["doc_id"].startswith(prefix) for prefix in prefixes)]


def build_probe(retriever: Retriever, query: str, prefixes: list[str],
                position: int, rng: random.Random, pool: int = 50) -> list[int]:
    candidates = candidate_pool(retriever, query, pool)
    relevant = set(relevant_indexes(retriever, prefixes))
    candidates = [index for index in candidates if index not in relevant]
    filler = candidates[:position] + candidates[position + 1:]
    chosen = rng.choice(sorted(relevant))
    candidates = filler[:position] + [chosen] + filler[position:]
    return candidates[:pool]


def evaluate(retriever: Retriever, model: RerankModel | None, probe_items: list[dict],
             top_k: int = 5) -> dict:
    hits, ranks = 0, []
    for item in probe_items:
        candidates = item["candidates"]
        query = item["question"]
        if model is None:                       # heuristic: fusion order
            order = candidates
            scores = None
        else:
            bm25 = retriever.bm25_scores(query)
            dense = retriever.dense_scores(query)
            rows = np.array([features_for(retriever, query, i, bm25, dense,
                                          retriever.bm25.idf) for i in candidates],
                            dtype=np.float32)
            scores = model.score(rows)
            order = [candidates[p] for p in np.argsort(-scores)]
        rank = next((k + 1 for k, i in enumerate(order)
                     if any(retriever.chunks[i]["doc_id"].startswith(p)
                            for p in item["expected_docs"])), None)
        hits += int(rank is not None and rank <= top_k)
        ranks.append(rank)
    n = max(1, len(probe_items))
    return {"n": len(probe_items), "promotion_rate": round(hits / n, 4),
            "hit_ranks": ranks}


def main() -> None:
    parser = argparse.ArgumentParser(description="controlled rerank promotion probe")
    parser.add_argument("--index", default=str(HERE / "data" / "index"))
    parser.add_argument("--model", default=str(HERE / "data" / "rerank_model.json"))
    parser.add_argument("--qa", default=str(HERE / "qa" / "qa.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results" / "rerank_probe.json"))
    args = parser.parse_args()

    retriever = Retriever(Path(args.index))
    model = RerankModel.from_dict(json.loads(Path(args.model).read_text())["model"])
    qa = [json.loads(line) for line in Path(args.qa).read_text(encoding="utf-8").splitlines()]
    qa = [item for item in qa if item["answerable"]]

    rng = random.Random(args.seed)
    probe_items = []
    for item in qa:
        position = rng.randint(6, 20) - 1          # 0-based rank 6..20
        probe_items.append({
            "qid": item["qid"], "question": item["question"],
            "expected_docs": item["expected_docs"],
            "position": position + 1,
            "candidates": build_probe(retriever, item["question"],
                                      item["expected_docs"], position, rng),
        })

    baseline = evaluate(retriever, None, probe_items)
    learned = evaluate(retriever, model, probe_items)
    payload = {"probe": "relevant chunk placed at rank 6..20 of a 50-candidate pool",
               "positions": [item["position"] for item in probe_items],
               "fusion_order": baseline, "learned_rerank": learned}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"probe: {len(probe_items)} queries, relevant chunk forced to rank 6..20")
    print(f"fusion order promotion@5: {baseline['promotion_rate']:.3f}")
    print(f"learned rerank promotion@5: {learned['promotion_rate']:.3f}")
    print(f"learned hit ranks: {learned['hit_ranks']}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
