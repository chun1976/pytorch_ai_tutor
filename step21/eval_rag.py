#!/usr/bin/env python3
"""Step 21.8: retrieval + answer evaluation.

Metrics:
  recall@k   — at least one retrieved chunk contains all question keywords
  MRR        — reciprocal rank of the first relevant chunk
  nDCG@k     — binary relevance
  citation   — every [n] in the answer maps to an existing evidence item
  abstention — unanswerable questions must be refused
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from rag_pipeline import answer
from retriever import Retriever

HERE = Path(__file__).resolve().parent


def is_relevant(doc_id: str, expected_prefixes: list[str]) -> bool:
    """Document-level ground truth: a chunk counts if its doc matches a prefix."""
    return any(doc_id.startswith(prefix) for prefix in expected_prefixes)


def evaluate_mode(retriever: Retriever, qa: list[dict], mode: str, top_k: int,
                  rerank: bool) -> dict:
    recalls, reciprocal, ndcg = [], [], []
    latencies = []
    for item in qa:
        if not item["answerable"]:
            continue
        started = time.perf_counter()
        results = retriever.search(item["question"], mode=mode, top_k=top_k, rerank=rerank)
        latencies.append((time.perf_counter() - started) * 1000)
        # One relevant chunk per document is enough; later chunks of the same doc
        # should not inflate nDCG.
        seen_docs: set[str] = set()
        ranks: list[int] = []
        for rank, result in enumerate(results):
            if result["doc_id"] in seen_docs:
                continue
            if is_relevant(result["doc_id"], item["expected_docs"]):
                ranks.append(rank)
            seen_docs.add(result["doc_id"])
        recalls.append(1.0 if ranks else 0.0)
        reciprocal.append(1.0 / (ranks[0] + 1) if ranks else 0.0)
        ndcg.append(1.0 / math.log2(ranks[0] + 2) if ranks else 0.0)
    n = max(1, len(recalls))
    return {
        "mode": mode,
        "rerank": rerank,
        "n": len(recalls),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(reciprocal) / n, 4),
        "ndcg_at_k": round(sum(ndcg) / n, 4),
        "latency_ms_mean": round(sum(latencies) / max(1, len(latencies)), 2),
    }


def check_abstention(retriever: Retriever, qa: list[dict], threshold: float) -> dict:
    unanswerable = [item for item in qa if not item["answerable"]]
    answerable = [item for item in qa if item["answerable"]]
    refused = sum(int(answer(item["question"], retriever, "hybrid", 5, threshold, False)["refused"])
                  for item in unanswerable)
    false_refusals = sum(int(answer(item["question"], retriever, "hybrid", 5, threshold, False)["refused"])
                         for item in answerable)
    return {
        "n_unanswerable": len(unanswerable),
        "refusal_rate": round(refused / max(1, len(unanswerable)), 4),
        "n_answerable": len(answerable),
        "false_refusal_rate": round(false_refusals / max(1, len(answerable)), 4),
    }


def check_citations(retriever: Retriever, qa: list[dict], threshold: float) -> dict:
    answerable = [item for item in qa if item["answerable"]]
    valid = 0
    answered = 0
    for item in answerable:
        result = answer(item["question"], retriever, "hybrid", 5, threshold, False)
        if result["refused"]:
            continue
        answered += 1
        valid += int(result.get("citations_valid", False))
    return {"n": answered, "citation_valid_rate": round(valid / max(1, answered), 4)}


def check_incremental(qa: list[dict]) -> dict:
    """Delete one document, verify its content disappears from the index."""
    import subprocess
    import sys
    import tempfile

    doc_id = "docs__tensorboard-guide.md"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(HERE / "embed_index.py"),
                        "--chunks", str(HERE / "data" / "chunks.jsonl"),
                        "--out", tmp, "--drop-doc", doc_id], check=True,
                       capture_output=True, text=True)
        temp_retriever = Retriever(Path(tmp))
        results = temp_retriever.search("tensorboard 的 aux_loss 如何记录", "bm25", 5)
        gone = all(result["doc_id"] != doc_id for result in results)
        meta = json.loads((Path(tmp) / "meta.json").read_text())
    return {"dropped_doc": doc_id, "removed_from_results": gone,
            "version": meta["version"], "chunks": meta["chunks"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="evaluate RAG retrieval and answers")
    parser.add_argument("--index", default=str(HERE / "data" / "index"))
    parser.add_argument("--qa", default=str(HERE / "qa" / "qa.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.46)
    parser.add_argument("--out", default=str(HERE / "results" / "rag_eval.json"))
    parser.add_argument("--skip-incremental", action="store_true")
    args = parser.parse_args()

    retriever = Retriever(Path(args.index))
    qa = [json.loads(line) for line in Path(args.qa).read_text(encoding="utf-8").splitlines()]

    configs = [("bm25", False), ("dense", False), ("hybrid", False), ("hybrid", True)]
    rows = [evaluate_mode(retriever, qa, mode, args.top_k, rerank) for mode, rerank in configs]

    payload = {
        "index": json.loads((Path(args.index) / "meta.json").read_text(encoding="utf-8")),
        "qa": {"total": len(qa), "answerable": sum(1 for item in qa if item["answerable"])},
        "retrieval": rows,
        "abstention": check_abstention(retriever, qa, args.threshold),
        "citations": check_citations(retriever, qa, args.threshold),
    }
    if not args.skip_incremental:
        payload["incremental"] = check_incremental(qa)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'mode':>8} {'rerank':>7} {'recall@5':>9} {'mrr':>6} {'ndcg@5':>7} {'ms':>7}")
    for row in rows:
        print(f"{row['mode']:>8} {str(row['rerank']):>7} {row['recall_at_k']:>9.3f} "
              f"{row['mrr']:>6.3f} {row['ndcg_at_k']:>7.3f} {row['latency_ms_mean']:>7.1f}")
    abst = payload["abstention"]
    print(f"abstention: refusal={abst['refusal_rate']:.3f} "
          f"false_refusal={abst['false_refusal_rate']:.3f} "
          f"(n={abst['n_unanswerable']}/{abst['n_answerable']})")
    print(f"citations: {payload['citations']['citation_valid_rate']:.3f} "
          f"(n={payload['citations']['n']})")
    if "incremental" in payload:
        print(f"incremental: {payload['incremental']}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
