#!/usr/bin/env python3
"""RQ-02: does a vector index beat pure lexical retrieval on top-3 hits?

Pre-registered in docs/research/RQ-02.md. Run once, report the interval, do not tune.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from memory_store import MemoryStore

HERE = Path(__file__).resolve().parent

CORPUS = [
    ("user prefers dark mode in the editor", "user", "preference"),
    ("user lives in Beijing and works remotely", "user", "fact"),
    ("deploys happen on Fridays after 3pm", "app", "procedure"),
    ("the staging database is reset every Monday", "app", "fact"),
    ("compaction summarises older conversation turns", "app", "fact"),
    ("memory tool stores facts in files across sessions", "app", "fact"),
    ("a2a exposes an agent card with capabilities", "app", "fact"),
    ("forgetting is benchmarked as a memory competency", "app", "fact"),
    ("user dislikes meetings before 10am", "user", "preference"),
    ("the retriever uses reciprocal rank fusion", "app", "procedure"),
    ("quantisation reduces int8 precision loss", "app", "fact"),
    ("kaggle provides 30 gpu hours per week", "app", "fact"),
]

# (query, target index) — first 8 share tokens, last 8 are paraphrases
QUERIES = [
    ("dark mode editor", 0), ("Beijing remote", 1), ("Fridays deploys", 2),
    ("staging reset Monday", 3), ("compaction summarise", 4),
    ("memory tool files", 5), ("agent card a2a", 6), ("forgetting competency", 7),
    ("night theme preference", 0), ("lives in China capital", 1),
    ("release schedule end of week", 2), ("test db refreshed weekly", 3),
    ("summarising long chats", 4), ("persistent notes across chats", 5),
    ("agent capability descriptor", 6), ("ability to forget", 7),
]


def build(root: Path, dim: int | None = None) -> tuple[MemoryStore, list[str]]:
    store = MemoryStore(root, dim=dim)
    ids = []
    for content, scope, kind in CORPUS:
        item = store.write(scope=scope, kind=kind, content=content, reason="RQ-02 corpus")
        ids.append(item["id"])
    return store, ids


def hit_at_3(items: list[dict], target: str) -> int:
    return int(any(item["id"] == target for item in items[:3]))


def bootstrap_diff(a: list[int], b: list[int], rounds: int = 2000) -> tuple[float, float, float]:
    rng = random.Random(42)
    n = len(a)
    diffs = []
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    mean = sum(b[i] - a[i] for i in range(n)) / n
    return round(mean, 3), round(diffs[int(0.025 * rounds)], 3), round(diffs[int(0.975 * rounds)], 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "results" / "retrieval.json"))
    parser.add_argument("--embedder", choices=("hash", "api"), default="hash")
    args = parser.parse_args()

    root = Path("/tmp/opencode/rq02_mem")
    if root.exists():
        for path in root.iterdir():
            path.unlink()
    dim = None
    if args.embedder == "api":
        import embed_api
        import memory_store
        texts = [content for content, _, _ in CORPUS] + [query for query, _ in QUERIES]
        vectors = embed_api.embed_many(texts)
        memory_store.embed = lambda text: vectors[text]      # same body, semantic vectors
        dim = len(next(iter(vectors.values())))

    store, ids = build(root, dim=dim)

    scores = {"lexical": [], "vector": [], "hybrid": []}
    rows = []
    for query, target_idx in QUERIES:
        target = ids[target_idx]
        got = {
            "lexical": store.search(query, limit=3),
            "vector": store.search_vector(query, limit=3),
            "hybrid": store.search_hybrid(query, limit=3),
        }
        hits = {name: hit_at_3(items, target) for name, items in got.items()}
        for name, value in hits.items():
            scores[name].append(value)
        rows.append({"query": query, "target": CORPUS[target_idx][0],
                     "paraphrase": query not in [q for q, _ in QUERIES[:8]],
                     **hits})

    summary = {}
    for name, values in scores.items():
        summary[name] = round(sum(values) / len(values), 3)
    vs_lex = bootstrap_diff(scores["lexical"], scores["hybrid"])
    vs_vec = bootstrap_diff(scores["lexical"], scores["vector"])

    def verdict(ci: tuple[float, float, float]) -> str:
        _, low, high = ci
        if low > 0:
            return "confirmed"
        if high < 0:
            return "refuted"
        return "inconclusive"

    payload = {
        "rq": "RQ-02",
        "corpus": len(CORPUS), "queries": len(QUERIES),
        "hit_at_3": summary,
        "hybrid_minus_lexical": {"mean": vs_lex[0], "ci95": [vs_lex[1], vs_lex[2]]},
        "vector_minus_lexical": {"mean": vs_vec[0], "ci95": [vs_vec[1], vs_vec[2]]},
        "verdict": {"hybrid": verdict(vs_lex), "vector": verdict(vs_vec)},
        "rows": rows,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("hit_at_3", "hybrid_minus_lexical",
                                              "vector_minus_lexical", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
