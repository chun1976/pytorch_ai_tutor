#!/usr/bin/env python3
"""Tests for step07/train_ddp.py — DDP model structure (no distributed execution)."""
from __future__ import annotations

import importlib.util
import pathlib
import unittest.mock

import pytest
import torch
import torch.nn as nn

# Mock matplotlib for step07 (imports pyplot)
import sys
sys.modules['matplotlib'] = unittest.mock.MagicMock()
sys.modules['matplotlib.pyplot'] = unittest.mock.MagicMock()

# Import step07/train_ddp.py directly via importlib
_step07_path = pathlib.Path(__file__).parent.parent / "step07" / "train_ddp.py"
_spec = importlib.util.spec_from_file_location("_step07_ddp", _step07_path)
_step07_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step07_mod)
VisionTransformer = _step07_mod.VisionTransformer
TransformerBlock = _step07_mod.TransformerBlock
MultiHeadAttention = _step07_mod.MultiHeadAttention


class TestMultiHeadAttention:
    """Verify MHA from step07."""

    def test_mha_output_shape(self) -> None:
        """MHA should return (output, attn_weights) with correct shapes."""
        attn = MultiHeadAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 10, 64)
        out, weights = attn(x)
        assert out.shape == (2, 10, 64)
        assert weights.shape == (2, 4, 10, 10)  # (B, H, N, N)

    def test_mha_invalid_config(self) -> None:
        """MHA should assert when d_model not divisible by num_heads."""
        with pytest.raises(AssertionError):
            MultiHeadAttention(d_model=100, num_heads=7)


class TestTransformerBlock:
    """Verify Transformer encoder block."""

    def test_block_output_shape(self) -> None:
        """Block should return (output, attn_weights) preserving shape."""
        block = TransformerBlock(d_model=64, num_heads=4, dropout=0.1)
        x = torch.randn(2, 10, 64)
        out, weights = block(x)
        assert out.shape == (2, 10, 64)
        assert weights.shape == (2, 4, 10, 10)


class TestVisionTransformer:
    """Verify ViT from step07."""

    def test_vit_output_shape(self) -> None:
        """ViT should accept (B, 1, 28, 28) and return (B, 10)."""
        model = VisionTransformer(
            patch_size=7, d_model=64, num_heads=4, num_layers=2, num_classes=10,
        )
        x = torch.randn(2, 1, 28, 28)
        out = model(x)
        assert out.shape == (2, 10), f"Expected (2, 10), got {out.shape}"

    def test_vit_single_sample(self) -> None:
        """ViT should handle batch size 1."""
        model = VisionTransformer(
            patch_size=7, d_model=64, num_heads=4, num_layers=1, num_classes=10,
        )
        x = torch.randn(1, 1, 28, 28)
        out = model(x)
        assert out.shape == (1, 10)

    def test_vit_deterministic(self) -> None:
        """ViT in eval mode should be deterministic."""
        model = VisionTransformer(
            patch_size=7, d_model=64, num_heads=4, num_layers=1, num_classes=10,
        )
        x = torch.randn(1, 1, 28, 28)
        model.eval()
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2)
