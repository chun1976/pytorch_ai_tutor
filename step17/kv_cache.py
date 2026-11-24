#!/usr/bin/env python3
"""Step 17: KV cache and incremental decoding.

The cached decoder lives here instead of inside ``step12/model.py`` on purpose
(see ``docs/adr/0001-step17-self-contained-inference.md``): Step 12's full
forward stays the untouched reference implementation, and the equivalence
check below is what keeps the two implementations honest.

Everything is plain PyTorch — no vLLM, no transformers.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
STEP12 = HERE.parent / "step12"


# ---------------------------------------------------------------------------
# Import Step 12 without polluting the top-level module namespace
# ---------------------------------------------------------------------------
def step12_model_module():
    """Load ``step12/model.py`` under a private module name."""
    if "step12_model" in sys.modules:
        return sys.modules["step12_model"]
    spec = importlib.util.spec_from_file_location("step12_model", STEP12 / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step12_model"] = module
    spec.loader.exec_module(module)
    return module


def step12_tokenizer_module():
    if "step12_tokenizer" in sys.modules:
        return sys.modules["step12_tokenizer"]
    spec = importlib.util.spec_from_file_location("step12_tokenizer", STEP12 / "tokenizer.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step12_tokenizer"] = module
    spec.loader.exec_module(module)
    return module


def load_tokenizer(path: Optional[str | Path] = None):
    """Load the Step 12 char-level tokenizer (``step12/data/tokenizer.json``)."""
    path = Path(path) if path else STEP12 / "data" / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"tokenizer not found: {path} (run step12/prepare_corpus.py first)")
    return step12_tokenizer_module().BPETokenizer.load(path)


def load_step12_model(
    which: Optional[str] = None,
    device: str = "cpu",
):
    """Load a Step 12 checkpoint, falling back to an untrained model.

    Order: ``sft.pt`` → ``pretrain.pt`` → ``latest.pt`` → ``best.pt`` → random.
    Returns ``(model, meta)`` where ``meta`` records what was actually loaded so
    the server and bench can print it (an "untrained" model must be visible,
    never silently passed off as trained).
    """
    model_mod = step12_model_module()
    GPT, GPTConfig = model_mod.GPT, model_mod.GPTConfig

    ckpt_dir = STEP12 / "checkpoints"
    candidates = [which] if which else ["sft.pt", "pretrain.pt", "latest.pt", "best.pt"]
    for name in candidates:
        path = Path(name)
        # Explicit paths are relative to the caller's CWD; bare names map to checkpoints/.
        if not path.is_absolute() and not path.exists():
            path = ckpt_dir / name
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = GPTConfig(**ckpt["config"])
        model = GPT(config)
        model.load_state_dict(ckpt["model"], strict=True)
        model.to(device).eval()
        meta = {
            "source": str(path),
            "trained": True,
            "step": ckpt.get("step"),
            "val_loss": ckpt.get("val_loss"),
            "config": ckpt["config"],
        }
        return model, meta

    # Untrained fallback: still runnable, still honest about it.
    config = GPTConfig(d_model=128, n_heads=8, n_layers=2, vocab_size=1114,
                       max_seq_len=256, n_kv_heads=2)
    model = GPT(config).to(device).eval()
    meta = {"source": "random-init", "trained": False, "step": None,
            "val_loss": None, "config": config.__dict__ if hasattr(config, "__dict__") else {
                f: getattr(config, f) for f in config.__slots__}}
    return model, meta


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------
class KVCache:
    """Per-layer K/V store with a shared sequence length.

    Layout per layer: ``(batch, n_kv_heads, length, head_dim)``. Growth is a
    ``torch.cat`` per step — deliberately naive, because the point of the
    chapter is the memory/speed trade-off, not allocator engineering (that is
    what ``paged_kv.py`` visits next).
    """

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        batch_size: int = 1,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.batch_size = batch_size
        self.dtype = dtype
        self.device = torch.device(device)
        self._k: list[Optional[torch.Tensor]] = [None] * n_layers
        self._v: list[Optional[torch.Tensor]] = [None] * n_layers
        self.length = 0

    @classmethod
    def for_model(cls, model, batch_size: int = 1) -> "KVCache":
        cfg = model.config
        return cls(
            n_layers=cfg.n_layers,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            batch_size=batch_size,
            dtype=next(model.parameters()).dtype,
            device=next(model.parameters()).device,
        )

    # -- writes ------------------------------------------------------------
    def update_layer(self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append one layer's new K/V. Does *not* advance ``length``."""
        if k_new.size(1) != self.n_kv_heads or k_new.size(-1) != self.head_dim:
            raise ValueError(
                f"layer {layer}: expected (B, {self.n_kv_heads}, T, {self.head_dim}), "
                f"got {tuple(k_new.shape)}"
            )
        if self._k[layer] is None:
            self._k[layer], self._v[layer] = k_new, v_new
        else:
            self._k[layer] = torch.cat([self._k[layer], k_new], dim=2)
            self._v[layer] = torch.cat([self._v[layer], v_new], dim=2)

    def commit(self, n_tokens: int) -> None:
        self.length += n_tokens

    def truncate(self, length: int) -> None:
        """Drop everything past ``length`` — used to roll back rejected drafts."""
        if length < 0 or length > self.length:
            raise ValueError(f"cannot truncate to {length} (current {self.length})")
        if length == self.length:
            return
        for layer in range(self.n_layers):
            if self._k[layer] is None:
                continue
            if length == 0:
                self._k[layer] = None
                self._v[layer] = None
            else:
                self._k[layer] = self._k[layer][:, :, :length, :].contiguous()
                self._v[layer] = self._v[layer][:, :, :length, :].contiguous()
        self.length = length

    # -- reads -------------------------------------------------------------
    def get(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._k[layer] is None:
            raise RuntimeError(f"layer {layer} has no cache yet")
        return self._k[layer], self._v[layer]

    def k_list(self) -> list[torch.Tensor]:
        return [self._k[i] for i in range(self.n_layers)]

    def v_list(self) -> list[torch.Tensor]:
        return [self._v[i] for i in range(self.n_layers)]

    def nbytes(self) -> int:
        total = 0
        for t in self._k:
            if t is not None:
                total += t.numel() * t.element_size()
        for t in self._v:
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def reset(self) -> None:
        self._k = [None] * self.n_layers
        self._v = [None] * self.n_layers
        self.length = 0

    def __len__(self) -> int:
        return self.length

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (f"KVCache(layers={self.n_layers}, kv_heads={self.n_kv_heads}, "
                f"len={self.length}, bytes={self.nbytes()})")


# ---------------------------------------------------------------------------
# RoPE helpers (Step 12 stores cos/sin tables as buffers on each attention)
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _rope_range(attn, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin for ``length`` consecutive positions starting at ``start``."""
    half = attn.head_dim // 2
    cos = attn.rope_cos[..., start:start + length, :half]
    sin = attn.rope_sin[..., start:start + length, :half]
    return cos, sin


def _rope_positions(attn, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin for one token per batch row at arbitrary ``positions`` (B,)."""
    half = attn.head_dim // 2
    table_cos = attn.rope_cos[0, 0]  # (max_seq, head_dim)
    table_sin = attn.rope_sin[0, 0]
    positions = positions.to(table_cos.device)
    cos = table_cos[positions][..., :half][:, None, None, :]  # (B,1,1,half)
    sin = table_sin[positions][..., :half][:, None, None, :]
    return cos, sin


# ---------------------------------------------------------------------------
# Cached forward
# ---------------------------------------------------------------------------
def cached_forward(model, input_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """Forward ``input_ids`` on top of ``cache`` and grow the cache.

    Supports both prefill (several tokens at position 0) and verify-style
    blocks (several tokens at position > 0) through an explicit causal mask.
    Returns logits ``(B, T, vocab)``.
    """
    batch, n_new = input_ids.shape
    pos = cache.length
    if pos + n_new > model.config.max_seq_len:
        raise ValueError(
            f"sequence length {pos + n_new} exceeds max_seq_len {model.config.max_seq_len}"
        )

    x = model.dropout(model.embed(input_ids))
    for index, block in enumerate(model.blocks):
        attn = block.attn
        hidden = block.norm1(x)

        q = attn.W_q(hidden).view(batch, n_new, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.W_k(hidden).view(batch, n_new, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.W_v(hidden).view(batch, n_new, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        cos, sin = _rope_range(attn, pos, n_new)
        q = _rotate_half(q, cos, sin)
        k = _rotate_half(k, cos, sin)

        cache.update_layer(index, k, v)
        k_all, v_all = cache.get(index)
        if attn.repeat_kvs > 1:
            k_rep = k_all.repeat_interleave(attn.repeat_kvs, dim=1)
            v_rep = v_all.repeat_interleave(attn.repeat_kvs, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        # Query t (absolute position pos+t) sees keys 0..pos+t.
        mask = torch.ones(n_new, pos + n_new, dtype=torch.bool, device=input_ids.device).tril(diagonal=pos)
        out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(batch, n_new, attn.d_model)
        x = x + attn.attn_dropout(attn.W_o(out))
        x = x + block.ff(block.norm2(x))

    cache.commit(n_new)
    return model.lm_head(model.norm(x))


# ---------------------------------------------------------------------------
# Generation: cached vs the Step 12 baseline
# ---------------------------------------------------------------------------
def _sample(logits: torch.Tensor, temperature: float, top_k: Optional[int]) -> torch.Tensor:
    if top_k is not None:
        values, _ = torch.topk(logits, top_k)
        logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def cached_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    cache: Optional[KVCache] = None,
) -> dict:
    """Incremental decode. Returns tokens plus timing/TTFT information."""
    cache = cache if cache is not None else KVCache.for_model(model, input_ids.size(0))
    tokens = input_ids
    ttft_s: Optional[float] = None
    start = time.perf_counter()

    logits = cached_forward(model, tokens, cache)
    next_id = _sample(logits[:, -1, :], temperature, top_k)
    ttft_s = time.perf_counter() - start
    tokens = torch.cat([tokens, next_id], dim=1)

    new_tokens = 1
    while new_tokens < max_new_tokens:
        if eos_token_id is not None and bool((next_id == eos_token_id).all()):
            break
        logits = cached_forward(model, next_id, cache)
        next_id = _sample(logits[:, -1, :], temperature, top_k)
        tokens = torch.cat([tokens, next_id], dim=1)
        new_tokens += 1

    elapsed = time.perf_counter() - start
    return {
        "tokens": tokens,
        "new_tokens": new_tokens,
        "ttft_s": ttft_s,
        "elapsed_s": elapsed,
        "tokens_per_s": new_tokens / elapsed if elapsed > 0 else float("inf"),
        "cache_bytes": cache.nbytes(),
        "cache_len": cache.length,
    }


def uncached_generate(model, input_ids: torch.Tensor, max_new_tokens: int) -> dict:
    """Baseline: re-run the full forward on the whole prefix every step."""
    start = time.perf_counter()
    with torch.no_grad():
        tokens = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    elapsed = time.perf_counter() - start
    return {
        "tokens": tokens,
        "new_tokens": tokens.size(1) - input_ids.size(1),
        "elapsed_s": elapsed,
        "tokens_per_s": (tokens.size(1) - input_ids.size(1)) / elapsed if elapsed else float("inf"),
    }


# ---------------------------------------------------------------------------
# Equivalence + benchmark
# ---------------------------------------------------------------------------
@torch.no_grad()
def check_cache_equivalence(
    model,
    prompt_len: int = 24,
    split: int = 12,
    seed: int = 0,
) -> dict:
    """Compare cached (prefill + decode) logits against one full forward."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (1, prompt_len), generator=generator)

    reference = model.forward(ids)["logits"]
    cache = KVCache.for_model(model)

    prefill = cached_forward(model, ids[:, :split], cache)
    decode = [cached_forward(model, ids[:, t:t + 1], cache) for t in range(split, prompt_len)]
    cached = torch.cat([prefill] + decode, dim=1)

    diff = (cached - reference).abs()
    return {
        "prompt_len": prompt_len,
        "split": split,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "tokens_checked": int(cached.size(1)),
    }


@torch.no_grad()
def bench_decode(model, prompt_len: int, new_tokens: int, repeats: int = 3, seed: int = 0) -> dict:
    """Wall-clock comparison of cached vs uncached greedy decode."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (1, prompt_len), generator=generator)

    # Warm-up (first call pays lazy init / allocation costs).
    cached_generate(model, ids, max_new_tokens=1)
    uncached_generate(model, ids, max_new_tokens=1)

    cached_times, uncached_times = [], []
    for _ in range(repeats):
        cached_times.append(cached_generate(model, ids, max_new_tokens=new_tokens)["elapsed_s"])
        uncached_times.append(uncached_generate(model, ids, max_new_tokens=new_tokens)["elapsed_s"])

    cached_median = statistics.median(cached_times)
    uncached_median = statistics.median(uncached_times)
    cache = KVCache.for_model(model)
    cached_forward(model, ids, cache)

    return {
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "device": str(next(model.parameters()).device),
        "cached_s": cached_median,
        "uncached_s": uncached_median,
        "speedup": uncached_median / cached_median if cached_median else float("inf"),
        "cache_bytes": cache.nbytes(),
    }


def merge_json(path: str | Path, key: str, payload: dict) -> Path:
    """Merge ``{key: payload}`` into a JSON file, creating parents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing[key] = payload
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="KV cache vs full-forward comparison")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=None, help="explicit checkpoint path")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default=str(HERE / "results" / "infer.json"))
    parser.add_argument("--note", default=None, help="free-form note stored with the result")
    parser.add_argument("--section", default="kv_cache",
                        help="JSON section key (use a distinct one for alternate checkpoints)")
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model, meta = load_step12_model(args.checkpoint, device=args.device)
    equivalence = check_cache_equivalence(model)

    timings = []
    for seq_len in args.seq_lens:
        if seq_len + args.new_tokens > model.config.max_seq_len:
            print(f"[skip] seq_len={seq_len} exceeds max_seq_len={model.config.max_seq_len}")
            continue
        timings.append(bench_decode(model, seq_len, args.new_tokens, repeats=args.repeats))

    for row in timings:
        row["target_speedup_gpu"] = 2.0
    payload = {
        "model": meta,
        "equivalence": equivalence,
        "decode": timings,
    }
    if args.note:
        payload["note"] = args.note
    merge_json(args.out, args.section, payload)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"model: {meta['source']} (trained={meta['trained']})")
    print(f"equivalence: max|Δlogits|={equivalence['max_abs_diff']:.3e} "
          f"over {equivalence['tokens_checked']} tokens")
    print(f"{'seq':>5} {'cached s':>9} {'full s':>9} {'speedup':>8} {'cache KB':>9}")
    for row in timings:
        print(f"{row['prompt_len']:>5} {row['cached_s']:>9.3f} {row['uncached_s']:>9.3f} "
              f"{row['speedup']:>8.2f} {row['cache_bytes'] / 1024:>9.1f}")
    print(f"\nresults → {args.out}")


if __name__ == "__main__":
    main()
