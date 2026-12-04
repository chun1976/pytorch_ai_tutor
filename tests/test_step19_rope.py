#!/usr/bin/env python3
"""Tests for Step 19: RoPE extension tables + needle task construction.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step19_rope.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP19 = _PROJECT_ROOT / "step19"
if str(_STEP19) not in sys.path:
    sys.path.insert(0, str(_STEP19))

from needle import KEY_ID, QUERY_ID, make_batch  # noqa: E402
from rope_ext import (  # noqa: E402
    build_tables,
    extend_rope,
    inv_freqs,
    scaled_inv_freqs,
    yarn_temperature,
)
from train_needle import step12_model_module  # noqa: E402


def tiny_model(max_seq_len: int = 64, head_dim: int = 8):
    module = step12_model_module()
    config = module.GPTConfig(
        d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        vocab_size=64, max_seq_len=max_seq_len, ffn_hidden=64, dropout=0.0,
    )
    return module.GPT(config).eval()


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def test_raw_tables_match_step12_buffers():
    model = tiny_model(max_seq_len=64)
    attn = model.blocks[0].attn
    cos, sin = build_tables(attn.head_dim, 64, method="raw")
    assert torch.allclose(cos, attn.rope_cos, atol=1e-6)
    assert torch.allclose(sin, attn.rope_sin, atol=1e-6)


def test_pi_is_raw_at_scaled_position():
    head_dim = 8
    factor = 4.0
    theta = inv_freqs(head_dim)
    positions = torch.arange(0, 8).float()

    raw_angles = torch.outer(positions / factor, theta)          # PI = raw at p/s
    pi_theta = scaled_inv_freqs(head_dim, "pi", factor)
    pi_angles = torch.outer(positions, pi_theta)
    assert torch.allclose(raw_angles, pi_angles, atol=1e-6)


def test_ntk_changes_base_per_dimension():
    head_dim = 16
    factor = 4.0
    ntk = scaled_inv_freqs(head_dim, "ntk", factor)
    expected_base = 10000.0 * factor ** (head_dim / (head_dim - 2))
    expected = 1.0 / (expected_base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    assert torch.allclose(ntk, expected, atol=1e-9)
    # dim 0 is base^0 = 1 in both tables; every other dim shrinks.
    raw = inv_freqs(head_dim)
    assert torch.isclose(ntk[0], raw[0])
    assert torch.all(ntk[1:] < raw[1:])
    # High-frequency dims shrink less than low-frequency dims.
    assert (raw[1] / ntk[1]) < (raw[-1] / ntk[-1])


def test_yarn_scales_only_long_wavelength_dims():
    head_dim = 32
    trained_len = 64
    factor = 4.0
    raw = inv_freqs(head_dim)
    yarn = scaled_inv_freqs(head_dim, "yarn", factor, trained_len=trained_len)
    wavelengths = 2 * math.pi / raw
    for theta_raw, theta_yarn, wavelength in zip(raw.tolist(), yarn.tolist(),
                                                 wavelengths.tolist()):
        ratio = theta_yarn / theta_raw
        if wavelength <= trained_len:
            assert math.isclose(ratio, 1.0, abs_tol=1e-6)
        elif wavelength >= trained_len * factor:
            assert math.isclose(ratio, 1 / factor, rel_tol=1e-6)
        else:
            assert 1 / factor < ratio < 1.0


def test_yarn_temperature_grows_with_factor():
    assert yarn_temperature(1.0) == 1.0
    assert yarn_temperature(4.0) > yarn_temperature(2.0) > 1.0


def test_invalid_factor_rejected():
    for method in ("pi", "ntk", "yarn"):
        try:
            scaled_inv_freqs(8, method, factor=1.0)
        except ValueError:
            continue
        raise AssertionError(f"{method} accepted factor=1")


# ---------------------------------------------------------------------------
# Patching a model
# ---------------------------------------------------------------------------
def test_extend_rope_rebuilds_all_layers():
    model = tiny_model(max_seq_len=64)
    report = extend_rope(model, "pi", factor=4.0, max_positions=128, trained_len=32)
    assert report["patched_layers"] == 2
    for block in model.blocks:
        assert block.attn.rope_cos.shape[-2] == 128
    # The model still runs at the extended length.
    with torch.no_grad():
        out = model(torch.randint(0, 64, (1, 128)))
    assert out["logits"].shape == (1, 128, 64)


# ---------------------------------------------------------------------------
# Needle task
# ---------------------------------------------------------------------------
def test_make_batch_places_key_value_and_query():
    ids, labels = make_batch(4, 64, depth=0.5, vocab_size=128,
                             generator=torch.Generator().manual_seed(0))
    assert ids.shape == (4, 64)
    for row in range(4):
        key_positions = (ids[row] == KEY_ID).nonzero().flatten().tolist()
        assert len(key_positions) == 1
        slot = key_positions[0]
        assert 0 <= slot <= 64 - 3
        assert ids[row, -2].item() == QUERY_ID
        assert ids[row, -1].item() != QUERY_ID
        assert labels[row, -1].item() == ids[row, slot + 1].item()
        assert int((labels[row] != -100).sum()) == 1


def test_make_batch_depth_bounds():
    low, _ = make_batch(1, 32, depth=0.0, vocab_size=64,
                        generator=torch.Generator().manual_seed(1))
    high, _ = make_batch(1, 32, depth=1.0, vocab_size=64,
                         generator=torch.Generator().manual_seed(1))
    assert int((low[0] == KEY_ID).nonzero()[0]) == 0
    assert int((high[0] == KEY_ID).nonzero()[0]) == 32 - 4


def test_make_batch_is_reproducible():
    a = make_batch(2, 32, 0.3, 64, generator=torch.Generator().manual_seed(7))
    b = make_batch(2, 32, 0.3, 64, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_needle_values_can_be_restricted():
    """A small answer set keeps the task about retrieval, not a 1000-way copy head."""
    generator = torch.Generator().manual_seed(3)
    for _ in range(5):
        ids, labels = make_batch(8, 64, 0.4, 1114, generator, n_values=8)
        values = labels[:, -1]
        assert torch.all(values >= 4) and torch.all(values < 12)


def test_answer_logits_is_shifted_by_one():
    logits = torch.zeros(2, 10, 5)
    logits[:, -2, :] = 7.0
    from needle import answer_logits
    assert torch.all(answer_logits(logits) == 7.0)


def test_accuracy_rejects_length_beyond_tables():
    """Silent shape errors are worse than a clear 'extend first' message."""
    model = tiny_model(max_seq_len=32)
    import pytest
    from needle import accuracy
    with pytest.raises(ValueError, match="extend_rope"):
        accuracy(model, 64, n_per_depth=1, vocab_size=64)


# ---------------------------------------------------------------------------
# Position-dependent (bucket) variant
# ---------------------------------------------------------------------------
from needle import BUCKET_QUERY_BASE, bucket_accuracy, make_bucket_batch  # noqa: E402


def test_bucket_batch_query_encodes_bucket_and_key_is_inside():
    generator = torch.Generator().manual_seed(5)
    length, n_buckets = 128, 8
    for bucket in range(n_buckets):
        ids, labels = make_bucket_batch(2, length, bucket, 256, generator,
                                        n_buckets=n_buckets)
        assert torch.all(ids[:, -2] == BUCKET_QUERY_BASE + bucket)
        span = length // n_buckets
        for row in range(ids.shape[0]):
            key_pos = int((ids[row] == KEY_ID).nonzero()[0])
            assert bucket * span <= key_pos < (bucket + 1) * span
            assert labels[row, -1].item() == ids[row, key_pos + 1].item()
            assert int((labels[row] != -100).sum()) == 1


def test_bucket_batch_validates_arguments():
    import pytest
    with pytest.raises(ValueError):
        make_bucket_batch(1, 64, 8, 128, n_buckets=8)
    with pytest.raises(ValueError):
        make_bucket_batch(1, 8, 0, 128, n_buckets=8)     # 8 buckets need >=16 tokens


def test_bucket_accuracy_reports_every_bucket():
    model = tiny_model(max_seq_len=64)
    report = bucket_accuracy(model, 64, n_buckets=8, n_per_bucket=2, batch_size=1,
                             vocab_size=64, seed=0)
    assert report["task"] == "bucket" and report["n_buckets"] == 8
    assert set(report["per_bucket"]) == {str(i) for i in range(8)}
    assert 0.0 <= report["macro"] <= 1.0
