#!/usr/bin/env python3
"""Step 21.5: vectorise chunks and build a versioned index.

Dense vectors are a hashed TF-IDF → truncated SVD (LSA) projection computed
locally. No model download: the chapter is about the indexing/versioning/caching
pipeline, and LSA is a legitimate (if weaker) dense retriever.

Index directory:
    vectors.npy   (n_chunks, dim)  L2-normalised
    vt.npy        (dim, hash_dim)  query projection
    idf.npy       (hash_dim,)
    ids.json      chunk ids in row order
    tokens.json   tokenised chunks (for BM25)
    meta.json     version, counts, params
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bm25 import tokenize

HERE = Path(__file__).resolve().parent


def hash_token(token: str, hash_dim: int) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % hash_dim


def tfidf_matrix(documents: list[list[str]], hash_dim: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(documents)
    counts = []
    df = np.zeros(hash_dim, dtype=np.float64)
    for tokens in documents:
        hashed = Counter(hash_token(token, hash_dim) for token in tokens)
        counts.append(hashed)
        df[list(hashed.keys())] += 1
    idf = np.log((n + 1) / (df + 1)) + 1.0

    matrix = np.zeros((n, hash_dim), dtype=np.float32)
    for row, hashed in enumerate(counts):
        for dim, count in hashed.items():
            matrix[row, dim] = (1.0 + math.log(count)) * idf[dim]
        norm = np.linalg.norm(matrix[row])
        if norm > 0:
            matrix[row] /= norm
    return matrix, idf.astype(np.float32)


def project_query(query: str, vt: np.ndarray, idf: np.ndarray, hash_dim: int) -> np.ndarray:
    vector = np.zeros(hash_dim, dtype=np.float32)
    for token, count in Counter(tokenize(query)).items():
        vector[hash_token(token, hash_dim)] += (1.0 + math.log(count)) * idf[hash_token(token, hash_dim)]
    dense = vector @ vt.T
    norm = np.linalg.norm(dense)
    return dense / norm if norm > 0 else dense


def load_cache(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="build dense + sparse index")
    parser.add_argument("--chunks", default=str(HERE / "data" / "chunks.jsonl"))
    parser.add_argument("--out", default=str(HERE / "data" / "index"))
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--hash-dim", type=int, default=4096)
    parser.add_argument("--drop-doc", default=None, help="incremental delete before rebuild")
    parser.add_argument("--cache", default=str(HERE / "data" / "cache" / "embed_cache.json"))
    args = parser.parse_args()

    chunks = [json.loads(line) for line in Path(args.chunks).read_text(encoding="utf-8").splitlines()]
    if args.drop_doc:
        before = len(chunks)
        chunks = [chunk for chunk in chunks if chunk["doc_id"] != args.drop_doc]
        print(f"[index] dropped doc {args.drop_doc}: {before} → {len(chunks)} chunks")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    previous = {}
    if (out / "meta.json").exists():
        previous = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    version = int(previous.get("version", 0)) + 1

    tokens = [tokenize(chunk["text"]) for chunk in chunks]
    matrix, idf = tfidf_matrix(tokens, args.hash_dim)
    # Truncated SVD of the (n, hash_dim) matrix: X ≈ U S Vt, keep `dim` components.
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    dim = min(args.dim, vt.shape[0])
    vectors = (u[:, :dim] * s[:dim]).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-9)

    cache = load_cache(Path(args.cache))
    hits = 0
    for row, chunk in enumerate(chunks):
        key = hashlib.sha1(chunk["text"].encode("utf-8")).hexdigest()
        if key in cache:
            hits += 1
        else:
            cache[key] = [round(float(value), 5) for value in vectors[row]]
    save_cache(Path(args.cache), cache)

    np.save(out / "vectors.npy", vectors)
    np.save(out / "vt.npy", vt[:dim].astype(np.float32))
    np.save(out / "idf.npy", idf)
    (out / "ids.json").write_text(json.dumps([chunk["chunk_id"] for chunk in chunks],
                                             ensure_ascii=False), encoding="utf-8")
    (out / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
    (out / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    meta = {
        "version": version,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "chunks": len(chunks),
        "documents": len({chunk["doc_id"] for chunk in chunks}),
        "dim": dim,
        "hash_dim": args.hash_dim,
        "dropped_doc": args.drop_doc,
        "cache_hits": hits,
        "action": "update" if args.drop_doc else "build",
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "versions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(meta, ensure_ascii=False) + "\n")

    print(f"[index] v{version}: {len(chunks)} chunks, {meta['documents']} docs, "
          f"dim={dim}, cache_hits={hits}/{len(chunks)}")
    print(f"[index] → {out}")


if __name__ == "__main__":
    main()
