#!/usr/bin/env python3
"""Step 19: needle-in-a-haystack task for measuring positional extrapolation.

Sequence layout (length L):

    [ distractors ... KEY value ... distractors ... QUERY filler ]

``KEY`` and ``QUERY`` are reserved ids (1 = <bos>, 2 = <eos>); content ids come
from 4..vocab-1. The label sits on the final position, so the predicting logits
are at ``T-2`` (the token right after QUERY is what gets scored). Only that one
position is supervised — the model is never trained to copy distractors.

Depth is ``position(KEY) / L``; "lost in the middle" shows up as a U-shaped
accuracy curve over depths.
"""
from __future__ import annotations

import argparse
from typing import Iterable

import torch

KEY_ID = 1
QUERY_ID = 2
FIRST_CONTENT_ID = 4


def make_batch(
    batch_size: int,
    length: int,
    depth: float,
    vocab_size: int,
    generator: torch.Generator | None = None,
    key_id: int = KEY_ID,
    query_id: int = QUERY_ID,
    n_values: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (input_ids, labels) with labels masked except the final position."""
    if length < 8:
        raise ValueError("length too short for a needle")
    ids = torch.randint(FIRST_CONTENT_ID, vocab_size, (batch_size, length),
                        generator=generator)
    # Restricting the answer set to a handful of ids keeps the task about
    # *retrieval*; a 1000-way copy head would dominate the learning budget.
    value_hi = FIRST_CONTENT_ID + n_values if n_values else vocab_size
    values = torch.randint(FIRST_CONTENT_ID, value_hi, (batch_size,),
                           generator=generator)

    # Keep three slots free: KEY, value, then the QUERY/filler pair at the end.
    slot = int(round(depth * (length - 4)))
    slot = max(0, min(slot, length - 4))
    ids[:, slot] = key_id
    ids[:, slot + 1] = values
    ids[:, -2] = query_id

    labels = torch.full_like(ids, -100)
    labels[:, -1] = values
    return ids, labels


def answer_logits(logits: torch.Tensor) -> torch.Tensor:
    """Logits that predict the labelled final token (the shift makes it T-2)."""
    return logits[:, -2, :]


@torch.no_grad()
def accuracy(
    model,
    length: int,
    depths: Iterable[float] = (0.1, 0.3, 0.5, 0.7, 0.9),
    n_per_depth: int = 20,
    batch_size: int = 4,
    vocab_size: int = 1114,
    seed: int = 0,
    n_values: int | None = None,
) -> dict:
    """Exact-match accuracy per depth plus the macro average."""
    model.eval()
    available = getattr(getattr(model, "blocks", [None])[0].attn, "rope_cos", None)
    if available is not None and available.size(-2) < length:
        raise ValueError(
            f"RoPE tables cover {available.size(-2)} positions; call rope_ext.extend_rope "
            f"for length={length} first"
        )
    generator = torch.Generator().manual_seed(seed)
    per_depth = {}
    for depth in depths:
        correct = total = 0
        while total < n_per_depth:
            take = min(batch_size, n_per_depth - total)
            ids, labels = make_batch(take, length, depth, vocab_size, generator,
                                     n_values=n_values)
            logits = answer_logits(model(ids)["logits"])
            prediction = logits.argmax(dim=-1)
            correct += int((prediction == labels[:, -1]).sum())
            total += take
        per_depth[f"{depth:.1f}"] = round(correct / total, 4)
    macro = sum(per_depth.values()) / len(per_depth)
    return {"length": length, "per_depth": per_depth, "macro": round(macro, 4),
            "n_per_depth": n_per_depth}


def main() -> None:
    parser = argparse.ArgumentParser(description="smoke-test needle generation")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--depth", type=float, default=0.5)
    args = parser.parse_args()

    ids, labels = make_batch(2, args.length, args.depth, 1114,
                             torch.Generator().manual_seed(0))
    key_pos = int((ids[0] == KEY_ID).nonzero()[0])
    print(f"length={ids.shape[1]} key_pos={key_pos} value={labels[0, -1].item()} "
          f"last_token={ids[0, -1].item()}")
    print("labelled positions:", int((labels != -100).sum()), "(expect 2)")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Position-dependent variant: the query selects an absolute eighth of the input
# ---------------------------------------------------------------------------
BUCKET_QUERY_BASE = 2          # query ids 2..9 (2=<eos>, 3=<unk> reused as ids)
BUCKET_CONTENT_START = 10
BUCKET_VALUES = 16


def make_bucket_batch(
    batch_size: int,
    length: int,
    bucket: int,
    vocab_size: int,
    generator: torch.Generator | None = None,
    n_buckets: int = 8,
    key_id: int = KEY_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KEY/value placed inside absolute bucket ``bucket``; query id encodes it."""
    if length < n_buckets * 2:
        raise ValueError("length too short for the requested number of buckets")
    if not 0 <= bucket < n_buckets:
        raise ValueError(f"bucket must be in [0, {n_buckets})")

    ids = torch.randint(BUCKET_CONTENT_START, vocab_size, (batch_size, length),
                        generator=generator)
    values = torch.randint(BUCKET_CONTENT_START, BUCKET_CONTENT_START + BUCKET_VALUES,
                           (batch_size,), generator=generator)

    span = length // n_buckets
    low = bucket * span
    high = min(low + span - 2, length - 4)
    slots = torch.randint(low, max(low + 1, high + 1), (batch_size,), generator=generator)
    row = torch.arange(batch_size)
    ids[row, slots] = key_id
    ids[row, slots + 1] = values
    ids[:, -2] = BUCKET_QUERY_BASE + bucket

    labels = torch.full_like(ids, -100)
    labels[:, -1] = values
    return ids, labels


@torch.no_grad()
def bucket_accuracy(
    model,
    length: int,
    n_buckets: int = 8,
    n_per_bucket: int = 20,
    batch_size: int = 4,
    vocab_size: int = 1114,
    seed: int = 0,
) -> dict:
    """Per-bucket exact match; the macro average is the headline number."""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    per_bucket = {}
    for bucket in range(n_buckets):
        correct = total = 0
        while total < n_per_bucket:
            take = min(batch_size, n_per_bucket - total)
            ids, labels = make_bucket_batch(take, length, bucket, vocab_size, generator,
                                            n_buckets=n_buckets)
            prediction = answer_logits(model(ids)["logits"]).argmax(dim=-1)
            correct += int((prediction == labels[:, -1]).sum())
            total += take
        per_bucket[str(bucket)] = round(correct / total, 4)
    macro = sum(per_bucket.values()) / len(per_bucket)
    return {"length": length, "task": "bucket", "n_buckets": n_buckets,
            "per_bucket": per_bucket, "macro": round(macro, 4),
            "n_per_bucket": n_per_bucket}
