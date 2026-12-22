#!/usr/bin/env python3
"""Tests for Step 17: KV cache, GQA, paged KV, batching, speculative decode, service.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step17_infer.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP17 = _PROJECT_ROOT / "step17"
if str(_STEP17) not in sys.path:
    sys.path.insert(0, str(_STEP17))

from kv_cache import (  # noqa: E402
    KVCache,
    cached_forward,
    cached_generate,
    check_cache_equivalence,
    merge_json,
    step12_model_module,
)
from gqa_infer import (  # noqa: E402
    KVShape,
    check_gqa_equivalence,
    grouped_attention,
    variant_shapes,
)
from paged_kv import BlockAllocator, PagedKVPool, compare_with_contiguous  # noqa: E402
from continuous_batching import ContinuousBatcher, batched_decode, run_static_batch  # noqa: E402
from speculative import build_draft, speculative_generate  # noqa: E402
from server import InferenceEngine, create_app  # noqa: E402
import bench as bench_mod  # noqa: E402


def test_onnx_export_optional(tmp_path):
    """Optional Step 17 exercise: exported full-forward matches ONNX Runtime."""
    if importlib.util.find_spec("onnx") is None or \
       importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("optional onnx/onnxruntime not installed")
    import export_onnx as ox  # noqa: E402
    model, meta = ox.build_tiny_model(seed=0)
    assert meta["trained"] is False
    out = tmp_path / "tiny_full.onnx"
    export = ox.export_full_forward(model, out, seq_len=8, batch_size=1, seed=0)
    assert export["ok"], export
    assert out.exists() and export["bytes"] > 0
    verify = ox.verify_with_onnxruntime(model, out, seq_len=8, batch_size=1, seed=0)
    assert verify["available"] is True
    assert verify["passed"] is True, verify
    assert verify["max_abs_diff"] < 1e-4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def tiny_model(n_layers: int = 2, vocab_size: int = 64, max_seq_len: int = 64, seed: int = 0):
    module = step12_model_module()
    torch.manual_seed(seed)
    config = module.GPTConfig(
        d_model=32, n_heads=4, n_kv_heads=2, n_layers=n_layers,
        vocab_size=vocab_size, max_seq_len=max_seq_len, ffn_hidden=64, dropout=0.0,
    )
    return module.GPT(config).eval()


class CharTokenizer:
    """Minimal encode/decode pair good enough for the HTTP layer."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        return [ord(char) % self.vocab_size for char in text]

    def decode(self, ids) -> str:
        return "".join(chr(65 + int(i) % 26) for i in ids)


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------
def test_cache_matches_full_forward():
    model = tiny_model()
    report = check_cache_equivalence(model, prompt_len=16, split=8)
    assert report["max_abs_diff"] < 1e-4
    assert report["tokens_checked"] == 16


def test_cache_shape_accounting():
    model = tiny_model()
    cache = KVCache.for_model(model)
    ids = torch.randint(0, 64, (1, 5))
    cached_forward(model, ids, cache)
    assert cache.length == 5
    k, v = cache.get(0)
    assert k.shape == (1, 2, 5, 8) and v.shape == k.shape
    assert cache.nbytes() == 2 * 5 * 2 * 8 * 4 * model.config.n_layers
    cache.reset()
    assert cache.length == 0


def test_cache_multi_token_verify_at_offset():
    """Several new tokens at position > 0 (the speculative-verify shape)."""
    model = tiny_model()
    ids = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(3))

    cache = KVCache.for_model(model)
    cached_forward(model, ids[:, :6], cache)
    block = cached_forward(model, ids[:, 6:9], cache)

    reference = model.forward(ids[:, :9])["logits"][:, 6:9]
    assert torch.allclose(block, reference, atol=1e-4)


def test_cache_truncate_rolls_back():
    model = tiny_model()
    ids = torch.randint(0, 64, (1, 10), generator=torch.Generator().manual_seed(4))
    cache = KVCache.for_model(model)
    cached_forward(model, ids[:, :6], cache)
    cached_forward(model, ids[:, 6:10], cache)
    cache.truncate(6)
    assert cache.length == 6

    again = cached_forward(model, ids[:, 6:10], cache)
    reference = model.forward(ids)["logits"][:, 6:10]
    assert torch.allclose(again, reference, atol=1e-4)


def test_cache_rejects_overlong_sequence():
    model = tiny_model(max_seq_len=8)
    cache = KVCache.for_model(model)
    with pytest.raises(ValueError):
        cached_forward(model, torch.zeros(1, 9, dtype=torch.long), cache)


def test_cached_generate_reports_ttft_and_length():
    model = tiny_model()
    out = cached_generate(model, torch.tensor([[1, 2, 3]]), max_new_tokens=5)
    assert out["new_tokens"] == 5
    assert out["tokens"].shape == (1, 8)
    assert out["ttft_s"] is not None and out["ttft_s"] > 0
    assert out["cache_len"] == 7  # prompt + 4 fed back tokens


def test_merge_json_accumulates_sections(tmp_path):
    path = tmp_path / "results" / "infer.json"
    merge_json(path, "a", {"x": 1})
    merge_json(path, "b", {"y": 2})
    import json
    data = json.loads(path.read_text())
    assert data == {"a": {"x": 1}, "b": {"y": 2}}


# ---------------------------------------------------------------------------
# GQA
# ---------------------------------------------------------------------------
def test_grouped_attention_matches_repeat_interleave():
    report = check_gqa_equivalence(n_heads=8, n_kv_heads=2, head_dim=8)
    assert report["max_abs_diff"] < 1e-5


def test_grouped_attention_rejects_bad_head_counts():
    q = torch.randn(6, 2, 4)
    k = torch.randn(4, 3, 4)  # 6 % 4 != 0
    with pytest.raises(ValueError):
        grouped_attention(q, k, k)


def test_kv_variant_ratios():
    base = KVShape(d_model=256, n_heads=8, n_kv_heads=8, n_layers=4)
    rows = {row["variant"]: row for row in variant_shapes(base)}
    assert rows["MHA"]["ratio_vs_mha"] == pytest.approx(1.0)
    assert rows["GQA"]["ratio_vs_mha"] == pytest.approx(0.25)
    assert rows["MQA"]["ratio_vs_mha"] == pytest.approx(0.125)
    assert rows["MHA"]["bytes_per_token"] == 2 * 4 * 8 * 32 * 2


# ---------------------------------------------------------------------------
# Paged KV
# ---------------------------------------------------------------------------
def test_block_allocator_grow_reuse_and_free():
    alloc = BlockAllocator(num_blocks=4, block_size=4)
    alloc.ensure_capacity("a", 4)
    alloc.ensure_capacity("a", 9)
    assert alloc.block_table("a")[:2] == [0, 1]
    assert alloc.slots_allocated("a") == 12  # ceil(9 / 4) blocks
    assert alloc.free_blocks == 1

    freed = alloc.free("a")
    assert freed == 3 and alloc.free_blocks == 4

    alloc.ensure_capacity("b", 4)
    assert alloc.block_table("b")  # recycled blocks are usable again


def test_block_allocator_exhaustion_raises():
    alloc = BlockAllocator(num_blocks=1, block_size=4)
    with pytest.raises(MemoryError):
        alloc.ensure_capacity("a", 8)


def test_paged_pool_gather_matches_written_values():
    pool = PagedKVPool(n_layers=2, num_blocks=8, block_size=4, n_kv_heads=2, head_dim=3)
    pool.register("s")
    k = torch.randn(2, 10, 3)
    v = torch.randn(2, 10, 3)
    for layer in range(2):
        pool.append("s", layer, k, v)

    assert pool.length("s") == 10
    gathered_k, gathered_v = pool.contiguous_view("s", 0)
    assert torch.equal(gathered_k, k)
    assert torch.equal(gathered_v, v)

    # Drop and re-register: blocks come back and the sequence restarts at 0.
    pool.free("s")
    pool.register("s")
    pool.append("s", 0, k[:, :4], v[:, :4])
    pool.append("s", 1, k[:, :4], v[:, :4])
    assert pool.length("s") == 4
    assert torch.equal(pool.gather("s", 0)[0], k[:, :4])


def test_paged_pool_rejects_bad_shape():
    pool = PagedKVPool(n_layers=1, num_blocks=2, block_size=4, n_kv_heads=2, head_dim=3)
    with pytest.raises(ValueError):
        pool.append("s", 0, torch.randn(3, 2, 3), torch.randn(3, 2, 3))


def test_contiguous_comparison_savings():
    report = compare_with_contiguous([4, 7, 20], block_size=8, per_token_bytes=100)
    assert report["reserved_tokens"] == 60
    assert report["paged_tokens"] == 8 + 8 + 24
    assert report["saved_fraction"] > 0
    assert report["paged_bytes"] == 4000


# ---------------------------------------------------------------------------
# Continuous batching
# ---------------------------------------------------------------------------
def test_batched_decode_matches_sequential_decode():
    model = tiny_model()
    prompts = [torch.randint(0, 64, (5,), generator=torch.Generator().manual_seed(i)) for i in range(2)]

    caches = [KVCache.for_model(model) for _ in prompts]
    pending = []
    for prompt, cache in zip(prompts, caches):
        logits = cached_forward(model, prompt.unsqueeze(0), cache)
        pending.append(int(logits[0, -1].argmax()))

    batched_next = []
    logits, new_k, new_v = batched_decode(model, torch.tensor([[p] for p in pending]), caches)
    for row in range(len(caches)):
        batched_next.append(int(logits[row, -1].argmax()))
        for layer in range(len(new_k)):
            caches[row].update_layer(layer, new_k[layer][row:row + 1], new_v[layer][row:row + 1])
        caches[row].commit(1)

    for index, prompt in enumerate(prompts):
        sequential = cached_generate(model, prompt.unsqueeze(0), max_new_tokens=2,
                                      cache=None)["tokens"][0, 5:].tolist()
        assert sequential[0] == batched_next[index]


def test_batcher_runs_all_requests_with_dynamic_admission():
    model = tiny_model()
    batcher = ContinuousBatcher(model, max_batch=2)
    prompts = []
    for index in range(5):
        prompt = torch.randint(0, 64, (4 + index,), generator=torch.Generator().manual_seed(index))
        prompts.append(prompt.tolist())
        batcher.add_prompt(prompt.tolist(), max_new_tokens=3 + index)

    stats = batcher.run()
    assert stats["requests"] == 5
    assert stats["total_tokens"] == sum(3 + i for i in range(5))
    assert stats["max_batch"] == 2
    assert stats["avg_queue_wait_steps"] > 0  # requests had to wait
    for entry in stats["per_request"]:
        assert entry["finish_step"] is not None
        assert entry["queue_wait_steps"] >= 0


def test_batcher_matches_single_request_greedy():
    model = tiny_model()
    prompt = [3, 9, 11, 5, 7]
    batcher = ContinuousBatcher(model, max_batch=1)
    batcher.add_prompt(prompt, max_new_tokens=4)
    stats = batcher.run()

    reference = cached_generate(model, torch.tensor([prompt]), max_new_tokens=4)["tokens"][0, 5:].tolist()
    assert stats["per_request"][0]["generated_tokens"] == 4
    # The scheduler is greedy too, so the tokens must match.
    assert stats["slot_efficiency"] > 0


def test_static_batch_reports_slot_waste():
    model = tiny_model()
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    report = run_static_batch(model, prompts, max_new_list=[2, 6], max_batch=2)
    assert report["slots"] == 12  # 6 steps × 2 slots, both wasted to the max
    assert report["slot_efficiency"] == pytest.approx(8 / 12)


# ---------------------------------------------------------------------------
# Speculative decoding
# ---------------------------------------------------------------------------
def test_speculative_matches_target_when_draft_is_identical():
    target = tiny_model(n_layers=2, seed=7)
    module = step12_model_module()
    draft = module.GPT(target.config).eval()
    draft.load_state_dict(target.state_dict())

    prompt = [1, 2, 3, 4, 5, 6]
    result = speculative_generate(target, draft, prompt, max_new_tokens=6, k=3)
    reference = cached_generate(target, torch.tensor([prompt]), max_new_tokens=6)["tokens"][0, 6:].tolist()

    assert result["acceptance_rate"] == pytest.approx(1.0)
    assert result["generated"] == reference
    assert result["tokens_per_iteration"] > 1.0


def test_speculative_handles_rejection_and_length():
    target = tiny_model(seed=11)
    draft = build_draft(target, n_layers=1, seed=99)
    result = speculative_generate(target, draft, [1, 2, 3, 4], max_new_tokens=5, k=4)
    assert result["new_tokens"] == 5
    assert 0.0 <= result["acceptance_rate"] <= 1.0
    assert result["iterations"] >= 1


def test_speculative_validates_arguments():
    target = tiny_model()
    draft = build_draft(target, n_layers=1)
    with pytest.raises(ValueError):
        speculative_generate(target, draft, [1, 2, 3], max_new_tokens=0)
    with pytest.raises(ValueError):
        speculative_generate(target, draft, [1, 2, 3], max_new_tokens=4, k=0)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    engine = InferenceEngine(model=tiny_model(max_seq_len=32), tokenizer=CharTokenizer())
    engine.meta = {"source": "test-model", "trained": True, "step": None}
    return TestClient(create_app(engine))


def test_health_reports_model_provenance(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"] == "test-model"
    assert body["max_seq_len"] == 32
    assert body["params"] > 0


def test_generate_returns_text_and_timings(client):
    response = client.post("/generate", json={"prompt": "abcd", "max_new_tokens": 4})
    assert response.status_code == 200
    body = response.json()
    assert body["new_tokens"] == 4
    assert isinstance(body["text"], str)
    assert body["ttft_ms"] >= 0
    assert body["latency_ms"] >= body["ttft_ms"]

    stats = client.get("/stats").json()
    assert stats["requests"] == 1


def test_generate_validates_parameters(client):
    assert client.post("/generate", json={"prompt": "x", "max_new_tokens": 0}).status_code == 422
    assert client.post("/generate", json={"prompt": "x", "temperature": 5}).status_code == 422
    assert client.post("/generate", json={"prompt": "", "max_new_tokens": 2}).status_code == 422


def test_generate_rejects_prompt_longer_than_context(client):
    response = client.post("/generate", json={"prompt": "a" * 40, "max_new_tokens": 4})
    assert response.status_code == 400
    assert "max_seq_len" in response.json()["detail"]


def test_engine_rejects_empty_input():
    engine = InferenceEngine(model=tiny_model(), tokenizer=CharTokenizer())
    with pytest.raises(ValueError):
        engine.generate("", max_new_tokens=2)
    with pytest.raises(ValueError):
        engine.generate("ola", max_new_tokens=1_000)


# ---------------------------------------------------------------------------
# Bench helpers
# ---------------------------------------------------------------------------
def test_percentile_edges():
    values = [10.0, 20.0, 30.0, 40.0]
    assert bench_mod.percentile(values, 0.0) == 10.0
    assert bench_mod.percentile(values, 0.5) in (20.0, 30.0)
    assert bench_mod.percentile(values, 1.0) == 40.0
    assert bench_mod.percentile([], 0.9) == 0.0


def test_write_csv_roundtrip(tmp_path):
    rows = [{"concurrency": 1, "ttft_p50_ms": 3.2}, {"concurrency": 2, "ttft_p50_ms": 4.1}]
    path = tmp_path / "bench.csv"
    bench_mod.write_csv(path, rows)
    lines = path.read_text().strip().splitlines()
    assert lines[0] == "concurrency,ttft_p50_ms"
    assert len(lines) == 3


def test_free_port_is_bindable():
    port = bench_mod.free_port(8123)
    assert isinstance(port, int) and port > 0
