#!/usr/bin/env python3
"""Step 17: MHA vs GQA vs MQA — KV cache size and decode cost.

GQA changes nothing about the Q side: every query head still has its own head,
but ``n_heads / n_kv_heads`` query heads share one K/V head. The KV cache is
therefore ``n_kv_heads``-times smaller than MHA's, at the price of expressing
the grouping either by ``repeat_interleave`` (what Step 12 does) or by explicit
grouped math (what this file verifies against it).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from kv_cache import (
    KVCache,
    cached_forward,
    cached_generate,
    load_step12_model,
    merge_json,
    step12_model_module,
)

HERE = __import__("pathlib").Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Cache size arithmetic
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KVShape:
    d_model: int
    n_heads: int
    n_kv_heads: int
    n_layers: int
    itemsize: int = 2  # fp16/bf16

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def bytes_per_token(self) -> int:
        """K and V, every layer, every kv head, one token."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.itemsize


def variant_shapes(base: KVShape) -> list[dict]:
    """MHA / GQA / MQA rows for one architecture, GQA keeping 1/4 of the heads."""
    grouped = max(1, base.n_heads // 4)
    rows = []
    for name, n_kv in (("MHA", base.n_heads), ("GQA", grouped), ("MQA", 1)):
        shape = KVShape(base.d_model, base.n_heads, n_kv, base.n_layers, base.itemsize)
        rows.append({
            "variant": name,
            "n_kv_heads": n_kv,
            "head_dim": shape.head_dim,
            "bytes_per_token": shape.bytes_per_token(),
            "ratio_vs_mha": shape.bytes_per_token() / base.bytes_per_token(),
        })
    return rows


# ---------------------------------------------------------------------------
# Numeric equivalence: repeat_interleave == explicit grouped math
# ---------------------------------------------------------------------------
def grouped_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention with explicit GQA grouping.

    ``q``: (H, T, D); ``k``/``v``: (KH, S, D); H must be a multiple of KH.
    """
    if q.size(0) % k.size(0) != 0:
        raise ValueError("n_heads must be a multiple of n_kv_heads")
    groups = q.size(0) // k.size(0)
    head_dim = q.size(-1)
    qg = q.view(k.size(0), groups, q.size(1), head_dim)
    scores = torch.matmul(qg, k.unsqueeze(1).transpose(-1, -2)) / math.sqrt(head_dim)
    weights = torch.softmax(scores, dim=-1)
    out = torch.matmul(weights, v.unsqueeze(1))  # (KH, groups, T, D)
    return out.reshape(q.size(0), q.size(1), head_dim)


def check_gqa_equivalence(
    n_heads: int = 8,
    n_kv_heads: int = 2,
    seq_q: int = 3,
    seq_kv: int = 7,
    head_dim: int = 8,
    seed: int = 0,
) -> dict:
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(n_heads, seq_q, head_dim, generator=generator)
    k = torch.randn(n_kv_heads, seq_kv, head_dim, generator=generator)
    v = torch.randn(n_kv_heads, seq_kv, head_dim, generator=generator)

    repeated = F.scaled_dot_product_attention(
        q.unsqueeze(0),
        k.repeat_interleave(n_heads // n_kv_heads, dim=0).unsqueeze(0),
        v.repeat_interleave(n_heads // n_kv_heads, dim=0).unsqueeze(0),
    ).squeeze(0)
    explicit = grouped_attention(q, k, v)
    return {
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "max_abs_diff": float((repeated - explicit).abs().max()),
    }


# ---------------------------------------------------------------------------
# Measured decode cost per variant (same d_model, different KV width)
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_variants(
    d_model: int = 256,
    n_heads: int = 8,
    n_layers: int = 4,
    vocab_size: int = 1114,
    max_seq_len: int = 256,
    prompt_len: int = 64,
    new_tokens: int = 16,
    repeats: int = 3,
    seed: int = 0,
) -> list[dict]:
    model_mod = step12_model_module()
    GPTConfig = model_mod.GPTConfig
    rows = []
    for name, n_kv in (("MHA", n_heads), ("GQA", max(1, n_heads // 4)), ("MQA", 1)):
        torch.manual_seed(seed)
        config = GPTConfig(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, vocab_size=vocab_size,
            max_seq_len=max_seq_len, n_kv_heads=n_kv,
        )
        model = model_mod.GPT(config).eval()

        generator = torch.Generator().manual_seed(seed)
        ids = torch.randint(0, vocab_size, (1, prompt_len), generator=generator)

        cache = KVCache.for_model(model)
        cached_forward(model, ids, cache)
        cache_bytes = cache.nbytes()

        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            cached_generate(model, ids, max_new_tokens=new_tokens)
            times.append(time.perf_counter() - start)
        best = min(times)
        rows.append({
            "variant": name,
            "n_kv_heads": n_kv,
            "cache_bytes_prompt": cache_bytes,
            "median_s": sorted(times)[len(times) // 2],
            "best_s": best,
            "tokens_per_s": new_tokens / best,
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="MHA/GQA/MQA KV cache comparison")
    parser.add_argument("--out", default=str(HERE / "results" / "infer.json"))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--bench", action="store_true", help="also time decode per variant")
    parser.add_argument("--seq-len", type=int, default=512, help="context length for size table")
    args = parser.parse_args()

    # The Step 12 architecture (4 layers, d_model 256, 8 heads, 2 kv heads).
    base = KVShape(d_model=256, n_heads=8, n_kv_heads=2, n_layers=4)
    rows_step12 = variant_shapes(KVShape(256, 8, 8, 4))
    for row in rows_step12:
        row["cache_bytes_at_seq"] = row["bytes_per_token"] * args.seq_len
        row["cache_mib_at_seq"] = row["cache_bytes_at_seq"] / 1024 ** 2

    # A realistic 7B shape, where the ratio is what actually matters.
    base7b = KVShape(d_model=4096, n_heads=32, n_kv_heads=32, n_layers=32)
    rows_7b = variant_shapes(base7b)
    for row in rows_7b:
        row["cache_bytes_at_seq"] = row["bytes_per_token"] * args.seq_len
        row["cache_mib_at_seq"] = row["cache_bytes_at_seq"] / 1024 ** 2

    payload = {
        "equivalence": check_gqa_equivalence(),
        "step12_arch": {
            "seq_len": args.seq_len,
            "header": "d_model=256, n_heads=8, n_layers=4; the GQA row is the shipped n_kv_heads=2",
            "variants": rows_step12,
        },
        "7b_arch": {
            "seq_len": args.seq_len,
            "header": "d_model=4096, n_heads=32, n_layers=32, fp16",
            "variants": rows_7b,
        },
    }
    if args.bench:
        payload["step12_bench"] = bench_variants()
    merge_json(args.out, "gqa", payload)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"GQA equivalence (repeat_interleave vs grouped math): "
          f"max|Δ|={payload['equivalence']['max_abs_diff']:.3e}")
    for label, block in (("step12 (d=256, 4 layers, 8 heads)", payload["step12_arch"]),
                         ("7B (d=4096, 32 layers, 32 heads)", payload["7b_arch"])):
        print(f"\n{label} @ seq={args.seq_len}")
        print(f"{'variant':>8} {'kv heads':>9} {'B/token':>10} {'ratio':>7} {'MiB':>9}")
        for row in block["variants"]:
            print(f"{row['variant']:>8} {row['n_kv_heads']:>9} {row['bytes_per_token']:>10} "
                  f"{row['ratio_vs_mha']:>7.2f} {row['cache_mib_at_seq']:>9.2f}")

    if args.bench:
        print("\nmeasured decode (step12 arch, prompt=64, new=16)")
        print(f"{'variant':>8} {'kv heads':>9} {'tok/s':>9} {'best s':>9}")
        for row in payload["step12_bench"]:
            print(f"{row['variant']:>8} {row['n_kv_heads']:>9} {row['tokens_per_s']:>9.2f} "
                  f"{row['best_s']:>9.3f}")
    print(f"\nresults → {args.out}")


if __name__ == "__main__":
    main()
