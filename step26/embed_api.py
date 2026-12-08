#!/usr/bin/env python3
"""Semantic embeddings via SiliconFlow (BAAI/bge-m3), with an on-disk cache.

Set ``SILICONFLOW_API_KEY``; results are cached by text hash so re-runs are free.
The offline hashing embedder in ``embed.py`` stays the default — this is opt-in.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

API = "https://api.siliconflow.cn/v1/embeddings"
MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
CACHE = Path(os.environ.get("EMBED_CACHE", "/tmp/opencode/emb_cache"))


def _key(text: str) -> str:
    return hashlib.sha256(f"{MODEL}:{text}".encode()).hexdigest()


def _load(text: str) -> np.ndarray | None:
    path = CACHE / f"{_key(text)}.npy"
    return np.load(path) if path.exists() else None


def _save(text: str, vector: np.ndarray) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / f"{_key(text)}.npy", vector)


def embed_many(texts: list[str]) -> dict[str, np.ndarray]:
    """Return {text: unit vector}; only missing texts hit the network."""
    missing = [t for t in texts if _load(t) is None]
    if missing:
        key = os.environ.get("SILICONFLOW_API_KEY")
        if not key:
            raise RuntimeError("SILICONFLOW_API_KEY is not set")
        payload = json.dumps({"model": MODEL, "input": missing}).encode()
        request = urllib.request.Request(
            API, data=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read())["data"]
        for text, item in zip(missing, data):
            vector = np.asarray(item["embedding"], dtype=np.float32)
            vector /= max(float(np.linalg.norm(vector)), 1e-12)
            _save(text, vector)

    out = {}
    for text in texts:
        vector = _load(text)
        if vector is not None:
            out[text] = vector
    return out


def embed(text: str) -> np.ndarray:
    return embed_many([text])[text]
