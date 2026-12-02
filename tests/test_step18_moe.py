#!/usr/bin/env python3
"""Tests for Step 18: router, aux loss, capacity/drop, param matching, training.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step18_moe.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP18 = _PROJECT_ROOT / "step18"
if str(_STEP18) not in sys.path:
    sys.path.insert(0, str(_STEP18))

from moe import MoEFFN, MoEStats, Router, load_balance_loss  # noqa: E402
from model_moe import (  # noqa: E402
    MoEGPT,
    build_pair,
    param_report,
    step12_model_module,
)
from train_compare import PackedDataset, batch_stream, evaluate, metric_loss, train  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class StubTokenizer:
    """char → id, deterministic, no file dependency."""

    def __init__(self, vocab: int = 64) -> None:
        self.vocab = vocab

    def encode(self, text: str) -> list[int]:
        return [ord(char) % self.vocab for char in text]

    def __len__(self) -> int:
        return self.vocab


def tiny_dataset(seq_len: int = 32, chunks: int = 64, vocab: int = 64) -> PackedDataset:
    text = "".join(chr(32 + (i * 7) % 90) for i in range(seq_len * chunks))
    return PackedDataset(text, StubTokenizer(vocab), seq_len)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
def test_router_topk_shapes_and_normalisation():
    torch.manual_seed(0)
    router = Router(d_model=16, n_experts=4, top_k=2)
    x = torch.randn(10, 16)
    weights, idx, probs = router(x)

    assert weights.shape == (10, 2) and idx.shape == (10, 2) and probs.shape == (10, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(10), atol=1e-6)
    for row in idx:
        assert len(set(row.tolist())) == 2  # top-k indices are distinct
    assert torch.allclose(probs.sum(dim=-1), torch.ones(10), atol=1e-6)


def test_router_rejects_bad_topk():
    with pytest.raises(ValueError):
        Router(d_model=8, n_experts=2, top_k=3)
    with pytest.raises(ValueError):
        Router(d_model=8, n_experts=2, top_k=0)


def test_balance_bias_only_changes_selection():
    torch.manual_seed(0)
    router = Router(d_model=8, n_experts=4, top_k=1)
    router.gate.weight.data.zero_()   # logits all 0 → ties broken by bias only
    x = torch.randn(6, 8)
    _, idx_before, probs_before = router(x)
    router.update_bias([0, 0, 6, 0], gamma=1.0)
    _, idx_after, probs_after = router(x)

    assert torch.allclose(probs_before, probs_after)          # weights untouched
    assert router.expert_bias[2] < 0 and router.expert_bias[0] > 0
    assert not torch.equal(idx_before, idx_after)             # selection shifted


# ---------------------------------------------------------------------------
# Aux loss
# ---------------------------------------------------------------------------
def test_aux_loss_uniform_is_one():
    idx = torch.tensor([[0], [1], [2], [3]])
    probs = torch.full((4, 4), 0.25)
    assert load_balance_loss(idx, probs, 4).item() == pytest.approx(1.0)


def test_aux_loss_collapse_is_n_experts():
    idx = torch.zeros(8, 1, dtype=torch.long)
    probs = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(8, 1)
    assert load_balance_loss(idx, probs, 4).item() == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# MoE layer
# ---------------------------------------------------------------------------
def test_moeffn_shapes_and_stats():
    torch.manual_seed(0)
    layer = MoEFFN(d_model=16, n_experts=4, top_k=2, expert_hidden=8)
    x = torch.randn(2, 5, 16)
    out = layer(x, collect_stats=True)

    assert out.shape == x.shape
    stats = layer.last_stats
    assert stats.n_tokens == 10 and stats.n_slots == 20
    assert len(stats.expert_counts) == 4
    assert sum(stats.expert_counts) <= 20
    assert stats.capacity == math.ceil(1.25 * 20 / 4)
    assert 0.0 <= stats.drop_rate <= 1.0
    assert 1.0 <= float(layer.last_aux.detach()) <= 4.0 + 1e-6


def test_moeffn_weights_sum_to_one_so_identical_experts_blend_once():
    """Two active experts with identical outputs must not double the FFN output."""
    # Large capacity so no token is dropped; with drops the blend is partial by design.
    layer = MoEFFN(d_model=8, n_experts=4, top_k=2, expert_hidden=4, capacity_factor=10.0)
    constant = torch.full((8,), 3.0)

    class Const(torch.nn.Module):
        def forward(self, x):
            return constant.expand(x.size(0), -1)

    layer.experts = torch.nn.ModuleList([Const() for _ in range(4)])
    x = torch.randn(3, 4, 8)
    out = layer(x)
    assert torch.allclose(out, constant.expand_as(out), atol=1e-6)


def test_capacity_drops_tokens():
    torch.manual_seed(0)
    layer = MoEFFN(d_model=8, n_experts=4, top_k=2, expert_hidden=4, capacity_factor=0.1)
    x = torch.randn(1, 16, 8)
    layer(x)
    assert layer.last_stats.dropped > 0
    assert layer.last_stats.drop_rate > 0


def test_expert_bias_update_moves_against_load():
    layer = MoEFFN(d_model=8, n_experts=4, top_k=1, expert_hidden=4)
    layer(x := torch.randn(1, 8, 8))
    layer.last_stats.expert_counts = [8, 0, 0, 0]
    before = layer.router.expert_bias.clone()
    layer.update_balance_bias(0.5)
    assert torch.all(layer.router.expert_bias[1:] > before[1:])
    assert layer.router.expert_bias[0] < before[0]


def test_stats_balance_ratio():
    stats = MoEStats(expert_counts=[10, 10, 10, 10], n_slots=40)
    assert stats.balance_ratio == pytest.approx(1.0)
    stats = MoEStats(expert_counts=[10, 5, 10, 10], n_slots=40)
    assert stats.balance_ratio == pytest.approx(2.0)
    stats = MoEStats(expert_counts=[10, 0, 10, 10], n_slots=40)
    assert stats.balance_ratio == float("inf")


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
def test_build_pair_matches_activated_ffn_params():
    dense, moe = build_pair(d_model=32, n_heads=4, n_layers=2, vocab_size=64,
                            seq_len=32, n_experts=4, top_k=2, expert_hidden=32)
    dense_report = param_report(dense)
    moe_report = param_report(moe)

    assert dense_report["activated_ffn_per_token"] == moe_report["activated_ffn_per_token"]
    assert moe_report["total"] > dense_report["total"]        # MoE stores more
    assert moe_report["router"] > 0
    assert isinstance(moe, MoEGPT) and isinstance(dense, step12_model_module().GPT)


def test_moe_forward_adds_aux_loss():
    dense, moe = build_pair(d_model=32, n_heads=4, n_layers=2, vocab_size=64,
                            seq_len=16, expert_hidden=32, aux_weight=0.5)
    ids = torch.randint(0, 64, (2, 16))
    out = moe(ids, ids)

    assert out["logits"].shape == (2, 16, 64)
    assert out["ce_loss"] is not None and out["aux_loss"] is not None
    assert out["loss"].item() == pytest.approx(
        out["ce_loss"].item() + 0.5 * float(out["aux_loss"].detach()), rel=1e-5
    )
    assert len(moe.routing_stats()) == 2


def test_moe_backward_reaches_router_and_experts():
    _, moe = build_pair(d_model=32, n_heads=4, n_layers=2, vocab_size=64,
                        seq_len=16, expert_hidden=32)
    ids = torch.randint(0, 64, (2, 16))
    loss = moe(ids, ids)["loss"]
    loss.backward()

    router_grad = moe.blocks[0].ff.router.gate.weight.grad
    expert_grad = moe.blocks[0].ff.experts[0].w1.weight.grad
    assert router_grad is not None and router_grad.abs().sum() > 0
    assert expert_grad is not None and expert_grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Training plumbing
# ---------------------------------------------------------------------------
def test_batch_stream_is_deterministic():
    dataset = tiny_dataset()
    a = batch_stream(dataset, 4, seed=0)
    b = batch_stream(dataset, 4, seed=0)
    assert torch.equal(next(a), next(b))


def test_train_reduces_loss_and_reports_balance():
    dense, moe = build_pair(d_model=32, n_heads=4, n_layers=2, vocab_size=64,
                            seq_len=32, expert_hidden=32, aux_weight=0.03)
    dataset = tiny_dataset(seq_len=32, chunks=40)
    history = train(moe, dataset, steps=30, batch_size=4, lr=3e-3, seed=0, balance_bias=0.01)

    assert history["last_loss"] < history["first_loss"]
    metrics = evaluate(moe, dataset, batches=2, batch_size=4, seed=1)
    assert metrics["ppl"] > 1.0
    assert metrics["bpc"] > 0
    assert len(metrics["expert_counts"]) == 4
    assert 0.0 <= metrics["drop_rate"] <= 1.0


def test_packed_dataset_chunks_and_chars_per_token():
    dataset = tiny_dataset(seq_len=32, chunks=8)
    assert len(dataset) == 8
    assert dataset.chunks.shape == (8, 32)
    assert dataset.chars_per_token == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Diagnostics (Step 18.1)
# ---------------------------------------------------------------------------
from diagnose_moe import (  # noqa: E402
    data_adequacy,
    expert_redundancy,
    gap_curve,
    routing_summary,
    verdict,
)


def test_routing_entropy_is_log_e_when_uniform():
    layer = MoEFFN(d_model=8, n_experts=4, top_k=2, expert_hidden=4)
    layer.router.gate.weight.data.zero_()          # all logits 0 → uniform probs
    layer(torch.randn(1, 6, 8))
    assert layer.last_stats.entropy == pytest.approx(math.log(4), abs=1e-5)


def test_expert_cosine_is_one_for_identical_experts():
    _, moe = build_pair(d_model=32, n_heads=4, n_layers=2, vocab_size=64,
                        seq_len=16, expert_hidden=32)
    # Make every expert in every block identical.
    for block in moe.blocks:
        reference = block.ff.experts[0]
        for index in range(1, block.ff.n_experts):
            block.ff.experts[index].load_state_dict(reference.state_dict())

    report = expert_redundancy(moe, torch.randint(0, 64, (2, 16)))
    for row in report:
        assert row["mean_off_diagonal_cosine"] == pytest.approx(1.0, abs=1e-4)
        assert row["cosine_matrix"][0][0] == pytest.approx(1.0, abs=1e-6)


def test_gap_curve_trends():
    widening = gap_curve([{"step": 1, "train_loss": 5.0, "val_loss": 5.1},
                          {"step": 2, "train_loss": 4.0, "val_loss": 4.6}])
    assert widening["trend"] == "widening"

    flat = gap_curve([{"step": 1, "train_loss": 5.0, "val_loss": 5.1},
                      {"step": 2, "train_loss": 4.9, "val_loss": 5.0}])
    assert flat["trend"] == "flat"

    shrinking = gap_curve([{"step": 1, "train_loss": 4.0, "val_loss": 4.6},
                           {"step": 2, "train_loss": 4.0, "val_loss": 4.05}])
    assert shrinking["trend"] == "shrinking"


def test_data_adequacy_math():
    dataset = tiny_dataset(seq_len=32, chunks=8)     # 256 packed tokens
    report = data_adequacy(dataset, 1000, 1500, steps=10, batch_size=4)
    assert report["tokens_seen"] == 10 * 4 * 32
    assert report["epochs_over_packed"] == pytest.approx(1280 / 256)
    assert report["unique_tokens_per_param_dense"] == pytest.approx(
        report["unique_source_chars"] / 1000, rel=1e-3
    )


def test_verdict_flags_drive_interpretation():
    adequacy = {"unique_tokens_per_param_dense": 0.05}
    redundancy = [{"mean_off_diagonal_cosine": 0.16}]
    routing = {"per_layer": [{"entropy_ratio": 0.77}]}

    specialise_but_starved = verdict(adequacy, redundancy, routing, {"dense": "widening"})
    assert specialise_but_starved["data_limited"] is True
    assert specialise_but_starved["experts_redundant"] is False
    assert "specialise" in specialise_but_starved["interpretation"]

    data_ok_redundant = verdict({"unique_tokens_per_param_dense": 20.0},
                                [{"mean_off_diagonal_cosine": 0.99}], routing, {"dense": "flat"})
    assert data_ok_redundant["data_limited"] is False
    assert data_ok_redundant["experts_redundant"] is True
    assert "routing" in data_ok_redundant["interpretation"]


def test_routing_summary_reports_entropy_and_counts():
    _, moe = build_pair(d_model=32, n_heads=4, n_layers=2, vocab_size=64,
                        seq_len=16, expert_hidden=32)
    report = routing_summary(moe, torch.randint(0, 64, (2, 16)), n_experts=4)
    assert len(report["per_layer"]) == 2
    for row in report["per_layer"]:
        assert row["max_entropy"] == pytest.approx(math.log(4), abs=1e-3)
        assert 0.0 <= row["entropy_ratio"] <= 1.0
        assert sum(row["expert_counts"]) <= 4 * 32


def test_metric_loss_excludes_aux_for_moe():
    """Reporting must compare CE, not CE + aux: aux would penalise MoE by ~0.06 nats."""
    dense, moe = build_pair(d_model=32, n_heads=4, n_layers=2, vocab_size=64,
                            seq_len=16, expert_hidden=32, aux_weight=0.5)
    ids = torch.randint(0, 64, (2, 16))
    moe_out = moe(ids, ids)
    dense_out = dense(ids, ids)

    assert metric_loss(moe_out).item() == pytest.approx(moe_out["ce_loss"].item(), rel=1e-6)
    assert metric_loss(moe_out).item() != pytest.approx(moe_out["loss"].item(), rel=1e-6)
    assert metric_loss(dense_out).item() == pytest.approx(dense_out["loss"].item(), rel=1e-6)
