#!/usr/bin/env python3
"""Step 17: continuous batching.

Static batching waits for the slowest request in a batch before starting the
next one; the GPU sits idle behind a long generation while short requests have
already finished. Continuous batching schedules per *step*: every iteration
decodes one token for each active request, finished requests leave, waiting
requests join at the first free slot.

Layout here is the honest CPU version: new requests are prefilled one at a
time (no chunked prefill), then all active requests decode in one padded
forward. Padding is left-aligned so a request's keys always end at the same
absolute position, and masked out of attention.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from kv_cache import (
    KVCache,
    _rotate_half,
    _rope_positions,
    cached_forward,
    cached_generate,
    load_step12_model,
    merge_json,
)

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Request bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class Request:
    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    arrival_step: int = 0
    generated: list[int] = field(default_factory=list)
    admit_step: Optional[int] = None
    finish_step: Optional[int] = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def done(self) -> bool:
        return len(self.generated) >= self.max_new_tokens

    def result(self) -> dict:
        return {
            "request_id": self.request_id,
            "prompt_len": self.prompt_len,
            "generated_tokens": self.max_new_tokens,
            "arrival_step": self.arrival_step,
            "admit_step": self.admit_step,
            "finish_step": self.finish_step,
            "queue_wait_steps": (self.admit_step - self.arrival_step) if self.admit_step is not None else None,
        }


@dataclass
class _Running:
    request: Request
    cache: KVCache
    pending: int  # token produced but not yet fed back into the cache


# ---------------------------------------------------------------------------
# One batched decode step
# ---------------------------------------------------------------------------
@torch.no_grad()
def batched_decode(model, tokens: torch.Tensor, caches: list[KVCache]) -> tuple[torch.Tensor, list, list]:
    """Decode one token per request, with left-padded KV and a pad mask.

    ``tokens``: (B, 1) pending token per request.
    ``caches``: per-request KV caches (possibly different lengths).
    Returns ``(logits (B, vocab), new_k, new_v)`` where each ``new_k[layer]`` is
    ``(B, kv_heads, 1, head_dim)`` and ready to commit to the matching cache.
    """
    batch = tokens.size(0)
    lengths = torch.tensor([cache.length for cache in caches], dtype=torch.long)
    max_len = int(lengths.max().item())

    x = model.dropout(model.embed(tokens))
    new_k: list[torch.Tensor] = []
    new_v: list[torch.Tensor] = []

    for index, block in enumerate(model.blocks):
        attn = block.attn
        hidden = block.norm1(x)

        q = attn.W_q(hidden).view(batch, 1, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.W_k(hidden).view(batch, 1, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.W_v(hidden).view(batch, 1, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        cos, sin = _rope_positions(attn, lengths)
        q = _rotate_half(q, cos, sin)
        k = _rotate_half(k, cos, sin)
        new_k.append(k)
        new_v.append(v)

        pad_k = torch.zeros(batch, attn.n_kv_heads, max_len, attn.head_dim,
                            dtype=k.dtype, device=k.device)
        pad_v = torch.zeros_like(pad_k)
        for row, cache in enumerate(caches):
            if cache.length:
                cached_k, cached_v = cache.get(index)
                pad_k[row, :, max_len - cache.length:, :] = cached_k[0]
                pad_v[row, :, max_len - cache.length:, :] = cached_v[0]

        k_all = torch.cat([pad_k, k], dim=2)
        v_all = torch.cat([pad_v, v], dim=2)
        if attn.repeat_kvs > 1:
            k_all = k_all.repeat_interleave(attn.repeat_kvs, dim=1)
            v_all = v_all.repeat_interleave(attn.repeat_kvs, dim=1)

        positions = torch.arange(max_len + 1).unsqueeze(0)
        visible = positions >= (max_len - lengths).unsqueeze(1)  # (B, max_len+1)
        out = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=visible[:, None, None, :]
        )
        out = out.transpose(1, 2).contiguous().view(batch, 1, attn.d_model)
        x = x + attn.attn_dropout(attn.W_o(out))
        x = x + block.ff(block.norm2(x))

    return model.lm_head(model.norm(x)), new_k, new_v


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
class ContinuousBatcher:
    def __init__(
        self,
        model,
        max_batch: int = 4,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> None:
        if max_batch <= 0:
            raise ValueError("max_batch must be positive")
        self.model = model
        self.max_batch = max_batch
        self.temperature = temperature
        self.top_k = top_k
        self.eos_token_id = eos_token_id

        self.waiting: deque[Request] = deque()
        self.active: list[_Running] = []
        self.step_index = 0
        self.completed: list[Request] = []
        self._batch_sizes: list[int] = []
        self._queue_waits: list[int] = []
        self._next_id = 0

    # -- submission --------------------------------------------------------
    def add(self, request: Request) -> None:
        request.arrival_step = self.step_index
        self.waiting.append(request)

    def add_prompt(self, prompt_ids: list[int], max_new_tokens: int) -> Request:
        request = Request(
            request_id=self._next_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
        )
        self._next_id += 1
        self.add(request)
        return request

    # -- scheduling --------------------------------------------------------
    def _sample(self, logits: torch.Tensor) -> torch.Tensor:
        if self.top_k is not None:
            values, _ = torch.topk(logits, self.top_k)
            logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
        if self.temperature <= 0:
            return torch.argmax(logits, dim=-1)
        probs = F.softmax(logits / self.temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @torch.no_grad()
    def _admit(self) -> None:
        """Prefill waiting requests until the batch is full."""
        while self.waiting and len(self.active) < self.max_batch:
            request = self.waiting.popleft()
            cache = KVCache.for_model(self.model, batch_size=1)
            prompt = torch.tensor([request.prompt_ids], dtype=torch.long,
                                  device=next(self.model.parameters()).device)
            logits = cached_forward(self.model, prompt, cache)
            first = self._sample(logits[:, -1, :])
            request.admit_step = self.step_index
            request.generated.append(int(first.item()))
            self._queue_waits.append(request.admit_step - request.arrival_step)
            self.active.append(_Running(request=request, cache=cache, pending=int(first.item())))

    @torch.no_grad()
    def step(self) -> bool:
        """Run one scheduling iteration. Returns True if any work happened."""
        self._admit()

        # Drop requests that already produced everything they needed during prefill.
        still_running = []
        for running in self.active:
            if running.request.done:
                running.request.finish_step = self.step_index
                self.completed.append(running.request)
            else:
                still_running.append(running)
        self.active = still_running

        if not self.active:
            self.step_index += 1
            return bool(self.waiting)

        self._batch_sizes.append(len(self.active))
        tokens = torch.tensor([[r.pending] for r in self.active], dtype=torch.long,
                              device=next(self.model.parameters()).device)
        logits, new_k, new_v = batched_decode(self.model, tokens, [r.cache for r in self.active])

        next_ids = self._sample(logits[:, -1, :])
        for row, running in enumerate(self.active):
            for layer in range(len(new_k)):
                running.cache.update_layer(layer, new_k[layer][row:row + 1], new_v[layer][row:row + 1])
            running.cache.commit(1)
            token = int(next_ids[row].item())
            running.request.generated.append(token)
            running.pending = token

            if (self.eos_token_id is not None and token == self.eos_token_id) or running.request.done:
                running.request.finish_step = self.step_index
                self.completed.append(running.request)

        self.active = [r for r in self.active if r.request.finish_step is None]
        self.step_index += 1
        return True

    def run(self, max_steps: int = 10_000) -> dict:
        start = time.perf_counter()
        while self.waiting or self.active:
            if self.step_index >= max_steps:
                raise RuntimeError(f"scheduler did not converge in {max_steps} steps")
            if not self.step():
                break
        elapsed = time.perf_counter() - start

        total_tokens = sum(len(r.generated) for r in self.completed)
        slots = sum(self._batch_sizes) + len(self.completed)  # decode slots + 1 prefill each
        return {
            "requests": len(self.completed),
            "steps": self.step_index,
            "total_tokens": total_tokens,
            "elapsed_s": elapsed,
            "tokens_per_s": total_tokens / elapsed if elapsed else float("inf"),
            "avg_batch_size": (sum(self._batch_sizes) / len(self._batch_sizes)) if self._batch_sizes else 0.0,
            "max_batch": self.max_batch,
            "slots": slots,
            "slot_efficiency": total_tokens / slots if slots else 0.0,
            "avg_queue_wait_steps": (sum(self._queue_waits) / len(self._queue_waits)) if self._queue_waits else 0.0,
            "per_request": [r.result() for r in self.completed],
        }


# ---------------------------------------------------------------------------
# Static baseline for comparison
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_static_batch(model, prompts: list[list[int]], max_new_list: list[int], max_batch: int) -> dict:
    """Static batching: fixed groups, decode every member until the longest is done.

    Requests that finish early keep consuming batch slots — that waste is the
    thing continuous batching removes.
    """
    start = time.perf_counter()
    groups = [list(range(i, min(i + max_batch, len(prompts)))) for i in range(0, len(prompts), max_batch)]
    useful_tokens = 0
    slots = 0
    steps_total = 0

    for group in groups:
        caches, pending = [], []
        for index in group:
            cache = KVCache.for_model(model)
            ids = torch.tensor([prompts[index]], dtype=torch.long)
            logits = cached_forward(model, ids, cache)
            pending.append(int(torch.argmax(logits[0, -1]).item()))
            caches.append(cache)
        target = max(max_new_list[i] for i in group)
        useful_tokens += sum(max_new_list[i] for i in group)
        slots += target * len(group)

        produced = 1
        while produced < target:
            tokens = torch.tensor([[token] for token in pending], dtype=torch.long)
            logits, new_k, new_v = batched_decode(model, tokens, caches)
            pending = torch.argmax(logits[:, -1, :], dim=-1).tolist()
            for row in range(len(group)):
                for layer in range(len(new_k)):
                    caches[row].update_layer(layer, new_k[layer][row:row + 1], new_v[layer][row:row + 1])
                caches[row].commit(1)
            produced += 1
            steps_total += 1

    elapsed = time.perf_counter() - start
    return {
        "requests": len(prompts),
        "total_tokens": useful_tokens,
        "elapsed_s": elapsed,
        "tokens_per_s": useful_tokens / elapsed if elapsed else float("inf"),
        "avg_batch_size": sum(len(g) for g in groups) / len(groups) if groups else 0.0,
        "steps": steps_total + len(prompts),
        "slots": slots,
        "slot_efficiency": useful_tokens / slots if slots else 0.0,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="continuous batching scheduler")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--max-batch", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare-static", action="store_true")
    parser.add_argument("--out", default=str(HERE / "results" / "infer.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model, meta = load_step12_model(args.checkpoint, device=args.device)

    # Mixed prompt lengths: continuous batching only shows its value when
    # requests finish at different times.
    generator = torch.Generator().manual_seed(args.seed)
    prompts = []
    for index in range(args.requests):
        length = max(4, args.prompt_len + (index % 5) * 4)
        prompts.append(torch.randint(0, model.config.vocab_size, (length,),
                                     generator=generator).tolist())

    batcher = ContinuousBatcher(model, max_batch=args.max_batch)
    # Heterogeneous lengths/exits: this is where continuous batching differs
    # from static batching.
    max_new_list = []
    for index, prompt in enumerate(prompts):
        wanted = max(2, args.max_new_tokens - (index % 4) * max(1, args.max_new_tokens // 4))
        max_new_list.append(wanted)
        batcher.add_prompt(prompt, max_new_tokens=wanted)
    stats = batcher.run()

    payload = {"model": meta, "continuous": stats}
    if args.compare_static:
        payload["static"] = run_static_batch(model, prompts, max_new_list, args.max_batch)
        payload["speedup_vs_static"] = (
            payload["static"]["elapsed_s"] / stats["elapsed_s"]
            if stats["elapsed_s"] else None
        )
    merge_json(args.out, "continuous_batching", payload)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"model: {meta['source']}  requests={stats['requests']}  max_batch={stats['max_batch']}")
    print(f"steps={stats['steps']}  tokens={stats['total_tokens']}  "
          f"avg_batch={stats['avg_batch_size']:.2f}  "
          f"avg_queue_wait={stats['avg_queue_wait_steps']:.2f} steps")
    print(f"continuous: {stats['tokens_per_s']:.1f} tok/s in {stats['elapsed_s']:.2f}s  "
          f"slot_efficiency={stats['slot_efficiency']:.1%}")
    if args.compare_static:
        static = payload["static"]
        print(f"static    : {static['tokens_per_s']:.1f} tok/s in {static['elapsed_s']:.2f}s  "
              f"slot_efficiency={static['slot_efficiency']:.1%}")
        print(f"wall-clock speedup: {payload['speedup_vs_static']:.2f}x")
    print(f"results → {args.out}")


if __name__ == "__main__":
    main()
