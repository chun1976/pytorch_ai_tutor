#!/usr/bin/env python3
"""Step 21.12: cross-encoder reranker (text pair → score), same probe as rerank.py.

Kept as a documented negative: on this corpus (625 chunks, synthetic labels) it
does not promote low-ranked relevant chunks either. Training is one epoch over
~4k pairs; the QA set is never used for fitting.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bm25 import tokenize
from probe_rerank import build_probe
from retriever import Retriever

HERE = Path(__file__).resolve().parent
MAXQ, MAXD = 24, 160


class CrossEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 64, layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=128,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Linear(dim, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ids != 0
        x = self.encoder(self.embed(ids), src_key_padding_mask=~mask)
        weights = mask.unsqueeze(-1).float()
        pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.head(pooled).squeeze(-1)


class Vocab:
    def __init__(self) -> None:
        self.ids = {"[PAD]": 0, "[SEP]": 1}
        self.frozen = False

    def encode(self, query: str, text: str) -> list[int]:
        q = [self._id(token) for token in tokenize(query)[:MAXQ]]
        d = [self._id(token) for token in tokenize(text)[:MAXD]]
        return q + [1] + d

    def _id(self, token: str) -> int:
        if token not in self.ids:
            if self.frozen:                     # eval: unknown query tokens → pad
                return 0
            self.ids[token] = len(self.ids)
        return self.ids[token]

    def __len__(self) -> int:
        return len(self.ids)


def pad(batch: list[list[int]]) -> torch.Tensor:
    width = max(len(row) for row in batch)
    out = torch.zeros(len(batch), width, dtype=torch.long)
    for row, ids in enumerate(batch):
        out[row, :len(ids)] = torch.tensor(ids)
    return out


def build_pairs(retriever: Retriever, vocab: Vocab, seed: int = 0):
    rng = random.Random(seed)
    pairs = []
    for index, chunk in enumerate(retriever.chunks):
        sentences = [s.strip() for s in re.split(r"(?<=[。！？])|(?<=[.!?])\s+|\n+",
                                                 chunk["text"]) if len(s.strip()) >= 12]
        query = max(sentences, key=len, default="")
        if len(query) < 8:
            continue
        bm25 = retriever.bm25_scores(query)
        pairs.append((vocab.encode(query, chunk["text"]), 1.0))
        others = [j for j in range(len(retriever.chunks)) if j != index]
        for j in rng.sample(others, 2):
            pairs.append((vocab.encode(query, retriever.chunks[j]["text"]), 0.0))
        for j in [int(x) for x in np.argsort(-bm25)[:6] if int(x) != index][:2]:
            pairs.append((vocab.encode(query, retriever.chunks[j]["text"]), 0.0))
    return pairs


@torch.no_grad()
def score_pairs(model: CrossEncoder, vocab: Vocab, query: str,
                indexes: list[int], retriever: Retriever) -> np.ndarray:
    model.eval()
    chunks = [vocab.encode(query, retriever.chunks[i]["text"]) for i in indexes]
    outputs = []
    for start in range(0, len(chunks), 32):
        outputs.append(model(pad(chunks[start:start + 32])))
    return torch.cat(outputs).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="cross-encoder reranker (negative result)")
    parser.add_argument("--index", default=str(HERE / "data" / "index"))
    parser.add_argument("--qa", default=str(HERE / "qa" / "qa.jsonl"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results" / "rerank_ce.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    retriever = Retriever(Path(args.index))
    vocab = Vocab()
    # Register *every* token (no truncation) before building the embedding table.
    for chunk in retriever.chunks:
        for token in tokenize(chunk["text"]):
            vocab._id(token)
    pairs = build_pairs(retriever, vocab, args.seed)
    vocab.frozen = True                          # vocabulary is fixed from here on
    model = CrossEncoder(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    order = list(range(len(pairs)))
    rng = random.Random(args.seed)
    for _ in range(args.epochs):
        rng.shuffle(order)
        for start in range(0, len(order) - 16, 16):
            batch = [pairs[i] for i in order[start:start + 16]]
            ids = pad([row[0] for row in batch])
            labels = torch.tensor([row[1] for row in batch])
            loss = F.binary_cross_entropy_with_logits(model(ids), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    qa = [json.loads(line) for line in Path(args.qa).read_text(encoding="utf-8").splitlines()]
    qa = [item for item in qa if item["answerable"]]

    rng = random.Random(args.seed)
    promotion = 0
    for item in qa:
        position = rng.randint(6, 20) - 1
        candidates = build_probe(retriever, item["question"], item["expected_docs"], position, rng)
        scores = score_pairs(model, vocab, item["question"], candidates, retriever)
        order_indexes = [candidates[pos] for pos in np.argsort(-scores)]
        rank = next((k + 1 for k, index in enumerate(order_indexes)
                     if any(retriever.chunks[index]["doc_id"].startswith(prefix)
                            for prefix in item["expected_docs"])), None)
        promotion += int(rank is not None and rank <= 5)

    # Reorder MRR on the real fusion top-5 (no injection).
    mrr_total = 0.0
    from rerank import candidate_pool
    for item in qa:
        candidates = candidate_pool(retriever, item["question"], 5)
        scores = score_pairs(model, vocab, item["question"], candidates, retriever)
        order_indexes = [candidates[pos] for pos in np.argsort(-scores)]
        rank = next((k + 1 for k, index in enumerate(order_indexes)
                     if any(retriever.chunks[index]["doc_id"].startswith(prefix)
                            for prefix in item["expected_docs"])), None)
        mrr_total += 1.0 / rank if rank else 0.0

    payload = {"promotion_at_5": round(promotion / len(qa), 4),
               "reorder_mrr": round(mrr_total / len(qa), 4),
               "pairs": len(pairs), "epochs": args.epochs,
               "note": "cross-encoder trained on synthetic body-sentence queries"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
