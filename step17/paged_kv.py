#!/usr/bin/env python3
"""Step 17: paged KV cache — block table instead of one contiguous buffer.

A naive server allocates ``max_seq_len`` slots per request up front, because it
cannot move an existing KV tensor when the sequence grows. Paged KV splits the
cache into fixed-size blocks and addresses them through a ``block_table``, so a
sequence can grow block by block and blocks can be recycled as requests finish.

This is a pure-tensor simulation of vLLM's idea: correct indexing, no CUDA
kernels, no real fragmentation control.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from kv_cache import merge_json

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Allocator
# ---------------------------------------------------------------------------
class BlockAllocator:
    """Owns the free-block list and one ``block_table`` per sequence."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))  # stack, low ids first
        self._tables: dict[str, list[int]] = {}

    # -- queries -----------------------------------------------------------
    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def block_table(self, seq_id: str) -> list[int]:
        if seq_id not in self._tables:
            raise KeyError(f"unknown sequence: {seq_id}")
        return list(self._tables[seq_id])

    def num_blocks_for(self, tokens: int) -> int:
        return math.ceil(tokens / self.block_size) if tokens else 0

    def slots_allocated(self, seq_id: str) -> int:
        return len(self._tables[seq_id]) * self.block_size

    # -- mutation ----------------------------------------------------------
    def register(self, seq_id: str) -> None:
        if seq_id in self._tables:
            raise ValueError(f"sequence already registered: {seq_id}")
        self._tables[seq_id] = []

    def ensure_capacity(self, seq_id: str, needed_tokens: int) -> int:
        """Allocate blocks until ``needed_tokens`` fit. Returns blocks added."""
        if seq_id not in self._tables:
            self.register(seq_id)
        table = self._tables[seq_id]
        needed_blocks = self.num_blocks_for(needed_tokens)
        added = 0
        while len(table) < needed_blocks:
            if not self._free:
                raise MemoryError(
                    f"out of KV blocks: need {needed_blocks}, have {len(table)} "
                    f"(pool exhausted at {self.num_blocks} blocks)"
                )
            table.append(self._free.pop())
            added += 1
        return added

    def free(self, seq_id: str) -> int:
        """Recycle a sequence's blocks (LIFO order is fine for a simulation)."""
        table = self._tables.pop(seq_id, None)
        if table is None:
            return 0
        self._free.extend(table)
        return len(table)

    def stats(self) -> dict:
        used = self.used_blocks
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "used_blocks": used,
            "free_blocks": self.free_blocks,
            "utilisation": used / self.num_blocks,
            "live_sequences": len(self._tables),
        }


# ---------------------------------------------------------------------------
# Pooled tensors
# ---------------------------------------------------------------------------
class PagedKVPool:
    """KV storage addressed as ``(block, slot)`` per layer."""

    def __init__(
        self,
        n_layers: int,
        num_blocks: int,
        block_size: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)
        self.allocator = BlockAllocator(num_blocks, block_size)
        shape = (num_blocks, block_size, n_kv_heads, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(n_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(n_layers)]
        self.lengths: dict[str, int] = {}

    # -- lifecycle ---------------------------------------------------------
    def register(self, seq_id: str) -> None:
        self.allocator.register(seq_id)
        self.lengths[seq_id] = 0

    def free(self, seq_id: str) -> None:
        self.allocator.free(seq_id)
        self.lengths.pop(seq_id, None)

    def length(self, seq_id: str) -> int:
        return self.lengths[seq_id]

    # -- writes ------------------------------------------------------------
    def append(self, seq_id: str, layer: int, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append ``(H, T, D)`` keys/values for one layer at the sequence tail."""
        if seq_id not in self.lengths:
            self.register(seq_id)
        start = self.lengths[seq_id]
        tokens = k_new.size(1)
        if k_new.shape[0] != self.n_kv_heads or k_new.size(-1) != self.head_dim:
            raise ValueError(f"expected (H={self.n_kv_heads}, T, D={self.head_dim}), got {tuple(k_new.shape)}")
        self.allocator.ensure_capacity(seq_id, start + tokens)

        table = self.allocator.block_table(seq_id)
        for t in range(tokens):
            position = start + t
            block = table[position // self.block_size]
            offset = position % self.block_size
            self.k[layer][block, offset] = k_new[:, t, :]
            self.v[layer][block, offset] = v_new[:, t, :]
        # Length is advanced by the caller once every layer has been written.
        if layer == self.n_layers - 1:
            self.lengths[seq_id] = start + tokens

    # -- reads -------------------------------------------------------------
    def gather(self, seq_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(H, L, D)`` K/V for the *logical* length of the sequence."""
        length = self.lengths[seq_id]
        if length == 0:
            empty = torch.zeros(self.n_kv_heads, 0, self.head_dim, dtype=self.dtype)
            return empty, empty.clone()
        table = self.allocator.block_table(seq_id)
        positions = torch.arange(length)
        block_ids = torch.tensor([table[p // self.block_size] for p in positions.tolist()])
        offsets = positions % self.block_size
        k = self.k[layer][block_ids, offsets].transpose(0, 1)  # (H, L, D)
        v = self.v[layer][block_ids, offsets].transpose(0, 1)
        return k, v

    def contiguous_view(self, seq_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather into a fresh contiguous tensor — what attention kernels need."""
        k, v = self.gather(seq_id, layer)
        return k.contiguous(), v.contiguous()

    # -- accounting --------------------------------------------------------
    def bytes_total(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k) + \
               sum(t.numel() * t.element_size() for t in self.v)

    def bytes_slots_allocated(self) -> int:
        """Bytes covered by blocks handed out, including internal waste."""
        itemsize = self.k[0].element_size() if self.k else 0
        return self.allocator.used_blocks * self.block_size * self.n_kv_heads * \
            self.head_dim * 2 * self.n_layers * itemsize

    def bytes_tokens(self) -> int:
        """Bytes that correspond to real tokens (no waste)."""
        tokens = sum(self.lengths.values())
        itemsize = torch.tensor([], dtype=self.dtype).element_size()
        return tokens * 2 * self.n_layers * self.n_kv_heads * self.head_dim * itemsize


# ---------------------------------------------------------------------------
# Comparison against naive contiguous reservation
# ---------------------------------------------------------------------------
def compare_with_contiguous(lengths: list[int], block_size: int, dtype_bytes: int = 4,
                            per_token_bytes: int = 4096) -> dict:
    """Naive server reserves ``max_len`` per request; paged reserves what is used."""
    reserved_tokens = len(lengths) * max(lengths, default=0)
    used_tokens = sum(lengths)
    paged_tokens = sum(math.ceil(n / block_size) * block_size for n in lengths)
    return {
        "sequences": len(lengths),
        "reserved_tokens": reserved_tokens,
        "used_tokens": used_tokens,
        "paged_tokens": paged_tokens,
        "contiguous_bytes": reserved_tokens * per_token_bytes,
        "paged_bytes": paged_tokens * per_token_bytes,
        "saved_fraction": 1 - (paged_tokens / reserved_tokens) if reserved_tokens else 0.0,
        "internal_waste_fraction": (paged_tokens - used_tokens) / paged_tokens if paged_tokens else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="paged KV block-table simulation")
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[8, 20, 33, 48])
    parser.add_argument("--out", default=str(HERE / "results" / "infer.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    pool = PagedKVPool(n_layers=2, num_blocks=args.blocks, block_size=args.block_size,
                       n_kv_heads=2, head_dim=8)
    trace = []
    for index, length in enumerate(args.seq_lens):
        seq_id = f"seq{index}"
        pool.register(seq_id)
        k = torch.randn(2, length, 8)
        for layer in range(pool.n_layers):
            pool.append(seq_id, layer, k + layer, k - layer)
        trace.append({
            "seq": seq_id,
            "length": length,
            "blocks": pool.allocator.block_table(seq_id),
            "allocated_tokens": pool.allocator.slots_allocated(seq_id),
            "waste_tokens": pool.allocator.slots_allocated(seq_id) - length,
        })
        # Verify the gather reconstructs exactly what was written.
        gathered, _ = pool.contiguous_view(seq_id, 0)
        assert torch.equal(gathered, k), f"gather mismatch for {seq_id}"

    comparison = compare_with_contiguous(args.seq_lens, args.block_size,
                                         per_token_bytes=2 * 2 * 2 * 8 * 4)
    payload = {
        "block_size": args.block_size,
        "pool": pool.allocator.stats(),
        "trace": trace,
        "vs_contiguous": comparison,
        "pool_bytes_total": pool.bytes_total(),
        "pool_bytes_used_tokens": pool.bytes_tokens(),
    }
    merge_json(args.out, "paged_kv", payload)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"pool: {args.blocks} blocks × {args.block_size} slots")
    print(f"{'seq':>6} {'len':>5} {'blocks':>16} {'slots':>6} {'waste':>6}")
    for row in trace:
        print(f"{row['seq']:>6} {row['length']:>5} {str(row['blocks']):>16} "
              f"{row['allocated_tokens']:>6} {row['waste_tokens']:>6}")
    stats = pool.allocator.stats()
    print(f"\nused {stats['used_blocks']}/{stats['num_blocks']} blocks "
          f"({stats['utilisation']:.1%}), {stats['live_sequences']} live sequences")
    print(f"vs contiguous reservation: saved {comparison['saved_fraction']:.1%}, "
          f"internal waste {comparison['internal_waste_fraction']:.1%}")
    print(f"results → {args.out}")


if __name__ == "__main__":
    main()
