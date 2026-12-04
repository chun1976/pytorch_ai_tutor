#!/usr/bin/env python3
"""Step 21.4: BM25 from scratch, with a CJK-friendly tokenizer.

Tokenizer: ASCII words as-is; CJK runs become unigrams + bigrams (no external
segmenter). BM25 follows the standard Okapi formula with k1 and b.
"""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        piece = match.group()
        if piece[0].isascii():
            tokens.append(piece)
        else:
            tokens.extend(piece)
            tokens.extend(piece[i:i + 2] for i in range(len(piece) - 1))
    return tokens


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.term_freqs: list[Counter] = []
        self.doc_len: list[int] = []
        self.idf: dict[str, float] = {}
        self.avg_len: float = 0.0

    def fit(self, documents: list[list[str]]) -> "BM25":
        self.doc_tokens = documents
        self.term_freqs = [Counter(doc) for doc in documents]
        self.doc_len = [len(doc) for doc in documents]
        total = sum(self.doc_len)
        self.avg_len = total / len(documents) if documents else 0.0

        document_frequency: Counter = Counter()
        for freqs in self.term_freqs:
            document_frequency.update(freqs.keys())
        n = len(documents)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }
        return self

    def score(self, query_tokens: list[str], index: int) -> float:
        freqs = self.term_freqs[index]
        length = self.doc_len[index] or 1
        score = 0.0
        for term in query_tokens:
            tf = freqs.get(term)
            if not tf:
                continue
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
            score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)
        return score

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        scored = [(index, self.score(tokens, index)) for index in range(len(self.doc_tokens))]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda item: -item[1])
        return scored[:top_k]
