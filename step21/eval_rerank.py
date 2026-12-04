#!/usr/bin/env python3
"""Step 21.10: compare fusion order, the failed heuristic rerank, and the learned one.

All numbers are measured on the same 10 answerable QA questions; the reranker was
trained only on synthetic (section-heading → chunk) pairs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from rerank import RerankModel, rerank
from retriever import Retriever

HERE = Path(__file__).resolve().parent


def first_relevant(results: list[dict], prefixes: list[str]) -> int | None:
    seen = set()
    for rank, result in enumerate(results):
        if result["doc_id"] in seen:
            continue
        seen.add(result["doc_id"])
        if any(result["doc_id"].startswith(prefix) for prefix in prefixes):
            return rank + 1
    return None


def evaluate(runner, qa: list[dict], name: str) -> dict:
    recalls, mrr, ndcg, latencies, ranks = [], [], [], [], {}
    for item in qa:
        started = time.perf_counter()
        results = runner(item["question"])
        latencies.append((time.perf_counter() - started) * 1000)
        rank = first_relevant(results, item["expected_docs"])
        ranks[item["qid"]] = rank
        recalls.append(1.0 if rank and rank <= 5 else 0.0)
        mrr.append(1.0 / rank if rank else 0.0)
        ndcg.append(1.0 / math.log2(rank + 1) if rank else 0.0)
    n = max(1, len(qa))
    return {
        "name": name,
        "recall_at_5": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrr) / n, 4),
        "ndcg_at_5": round(sum(ndcg) / n, 4),
        "latency_ms_mean": round(sum(latencies) / n, 2),
        "ranks": ranks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="reranker comparison")
    parser.add_argument("--index", default=str(HERE / "data" / "index"))
    parser.add_argument("--model", default=str(HERE / "data" / "rerank_model.json"))
    parser.add_argument("--qa", default=str(HERE / "qa" / "qa.jsonl"))
    parser.add_argument("--out", default=str(HERE / "results" / "rerank_eval.json"))
    args = parser.parse_args()

    retriever = Retriever(Path(args.index))
    model = RerankModel.from_dict(json.loads(Path(args.model).read_text())["model"])
    qa = [json.loads(line) for line in Path(args.qa).read_text(encoding="utf-8").splitlines()]
    qa = [item for item in qa if item["answerable"]]

    configs = {
        "hybrid": lambda query: retriever.search(query, "hybrid", 5, rerank=False),
        "heuristic": lambda query: retriever.search(query, "hybrid", 5, rerank=True),
        "learned_pool20": lambda query: rerank(retriever, query, model, pool=20, top_k=5),
        "learned_pool10": lambda query: rerank(retriever, query, model, pool=10, top_k=5),
        # Reorder-only: keep the fusion top-5 membership, let the model sort it.
        "learned_reorder5": lambda query: rerank(retriever, query, model, pool=5, top_k=5),
    }
    rows = [evaluate(runner, qa, name) for name, runner in configs.items()]

    base = rows[0]["ranks"]
    changes = []
    for item in qa:
        qid = item["qid"]
        row = {"qid": qid, "question": item["question"]}
        for result in rows:
            row[result["name"]] = result["ranks"][qid]
        if row["heuristic"] != base[qid] or row["learned_pool20"] != base[qid]:
            changes.append(row)

    def mrr_of(ranks: dict) -> dict:
        return {qid: (1.0 / rank if rank else 0.0) for qid, rank in ranks.items()}

    base_mrr = mrr_of(base)
    reorder = next(row for row in rows if row["name"] == "learned_reorder5")
    reorder_mrr = mrr_of(reorder["ranks"])
    diffs = [reorder_mrr[qid] - base_mrr[qid] for qid in base_mrr]
    better = sum(1 for value in diffs if value > 0)
    worse = sum(1 for value in diffs if value < 0)
    rng = random.Random(0)
    boot = [sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(5000)]
    boot.sort()

    payload = {
        "training": {"note": "synthetic section-heading pairs; see data/rerank_model.json"},
        "configs": rows,
        "rank_changes": changes,
        "reorder_vs_hybrid": {
            "mrr_delta_mean": round(sum(diffs) / len(diffs), 4),
            "better": better, "worse": worse, "same": len(diffs) - better - worse,
            "bootstrap_95ci": [round(boot[int(0.025 * len(boot))], 4),
                               round(boot[int(0.975 * len(boot))], 4)],
        },
        "qa": {"n": len(qa)},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'config':>15} {'recall@5':>9} {'mrr':>6} {'ndcg@5':>7} {'ms':>7}")
    for row in rows:
        print(f"{row['name']:>15} {row['recall_at_5']:>9.3f} {row['mrr']:>6.3f} "
              f"{row['ndcg_at_5']:>7.3f} {row['latency_ms_mean']:>7.1f}")
    reorder_stats = payload["reorder_vs_hybrid"]
    print(f"\nreorder-only vs hybrid: MRR {reorder_stats['mrr_delta_mean']:+.3f} "
          f"(better/worse/same={reorder_stats['better']}/{reorder_stats['worse']}/"
          f"{reorder_stats['same']}, 95% CI {reorder_stats['bootstrap_95ci']})")
    print("\nper-query first-relevant rank (blank = not in top-5):")
    for row in changes:
        print(f"  {row['qid']}  hybrid={row['hybrid']}  heuristic={row['heuristic']}  "
              f"learned={row['learned_pool20']}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
