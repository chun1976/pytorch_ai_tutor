#!/usr/bin/env python3
"""Step 26: a small vector index that can be rebuilt from the memory log.

Storage is a single ``.npz`` (ids + matrix) next to the SQLite index. 10k entries
of 512 floats is ~20 MB, which is why this is fine on a laptop but is *not* the
truth source: the JSONL log is (docs/adr/0004).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from embed import DIM


class VectorIndex:
    def __init__(self, root: Path | str, dim: int = DIM):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.ids: list[str] = []
        self.matrix = np.zeros((0, dim), dtype=np.float32)
        self._load()

    # ---------------------------------------------------------------- persist
    def _path(self) -> Path:
        return self.root / "vectors.npz"

    def _load(self) -> None:
        path = self._path()
        if path.exists():
            data = np.load(path, allow_pickle=False)
            self.ids = [str(i) for i in data["ids"]]
            self.matrix = data["matrix"].astype(np.float32)

    def save(self) -> None:
        np.savez(self._path(), ids=np.array(self.ids), matrix=self.matrix)

    # ------------------------------------------------------------------- api
    def add(self, item_id: str, vector: np.ndarray) -> None:
        if item_id in self.ids:
            self.matrix[self.ids.index(item_id)] = vector
            return
        self.ids.append(item_id)
        self.matrix = np.vstack([self.matrix, vector[None, :]])

    def remove(self, item_id: str) -> None:
        if item_id not in self.ids:
            return
        idx = self.ids.index(item_id)
        self.ids.pop(idx)
        self.matrix = np.delete(self.matrix, idx, axis=0)

    def search(self, vector: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        scores = self.matrix @ vector.astype(np.float32)
        order = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def __len__(self) -> int:
        return len(self.ids)


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: merge lexical and vector rankings without weights."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + position)
    return [item_id for item_id, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


def dump(ids: list[str], path: Path) -> None:
    path.write_text(json.dumps(ids), encoding="utf-8")
