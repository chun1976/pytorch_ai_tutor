#!/usr/bin/env python3
"""Step 26: offline embedder for the long-term memory index.

Default is a hashing embedder (char 3-grams + word tokens), so the course runs
with no model download and no network. It is **lexical**, not semantic: synonyms
get low similarity. That limitation is measured in tests on purpose — a real
embedding model is a drop-in replacement, not a different architecture.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable

import numpy as np

DIM = 512


def _features(text: str, char_n: int = 3) -> Iterable[str]:
    lowered = text.lower().strip()
    for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", lowered):
        if len(token) > 1:
            yield f"w:{token}"
    padded = f" {' '.join(re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]', lowered))} "
    for i in range(len(padded) - char_n + 1):
        gram = padded[i:i + char_n].strip()
        if gram:
            yield f"c:{gram}"


def embed(text: str, dim: int = DIM) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float32)
    for feature in _features(text):
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
