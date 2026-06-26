#!/usr/bin/env python3
"""Tests for step05/model_step5.py — Normalization + RoPE + attention."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn as nn

# Import step05/model_step5.py directly via importlib
_step05_path = pathlib.Path(__file__).parent.parent / "step05" / "model_step5.py"
_spec = importlib.util.spec_from_file_location("_step05_model", _step05_path)
_step05_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step05_mod)
MultiHeadAttention = _step05_mod.MultiHeadAttention
VisionTransformerStep5 = _step05_mod.VisionTransformerStep5


class TestMultiHeadAttention:
    """Verify multi-head attention implementation."""

    def test_mha_output_shape(self) -> None:
        """MHA should accept (B, N, D) and return (output, attn_weights)."""
        d_model, heads = 128, 4
        mha = MultiHeadAttention(d_model=d_model, num_heads=heads)
        x = torch.randn(2, 10, d_model)
        out, attn = mha(x)
        assert out.shape == (2, 10, d_model), f"Expected (2, 10, {d_model}), got {out.shape}"
        assert attn is None  # default return_attn=False

    def test_mha_with_attn(self) -> None:
        """MHA with return_attn=True should return attention weights."""
        d_model, heads = 64, 2
        mha = MultiHeadAttention(d_model=d_model, num_heads=heads)
        x = torch.randn(1, 8, d_model)
        out, attn = mha(x, return_attn=True)
        assert out.shape == (1, 8, d_model)
        assert attn is not None
        assert attn.shape == (1, heads, 8, 8)  # (B, H, N, N)

    def test_mha_head_dim_divisible(self) -> None:
        """MHA should work when d_model divisible by num_heads."""
        # This should NOT raise
        mha = MultiHeadAttention(d_model=128, num_heads=8)
        x = torch.randn(1, 4, 128)
        out, _ = mha(x)
        assert out.shape == (1, 4, 128)


class TestVisionTransformerStep5:
    """Verify Step 5 ViT with normalization and RoPE."""

    def test_vit_step5_default(self) -> None:
        """ViT Step5 should accept (B, 1, 28, 28) and return (output, attn)."""
        model = VisionTransformerStep5(
            patch_size=7, d_model=64, num_heads=2, num_layers=1,
            use_rope=False,
        )
        x = torch.randn(2, 1, 28, 28)
        out, attn = model(x)
        assert out.shape == (2, 10), f"Expected (2, 10), got {out.shape}"

    def test_vit_step5_with_rope(self) -> None:
        """ViT Step5 with RoPE should produce valid output."""
        model = VisionTransformerStep5(
            patch_size=7, d_model=64, num_heads=2, num_layers=1,
            use_rope=True,
        )
        x = torch.randn(2, 1, 28, 28)
        out, attn = model(x)
        assert out.shape == (2, 10)

    def test_vit_step5_attention_output(self) -> None:
        """ViT Step5 should return attention weights when requested."""
        model = VisionTransformerStep5(
            patch_size=7, d_model=64, num_heads=2, num_layers=1,
            use_rope=False,
        )
        x = torch.randn(1, 1, 28, 28)
        out, attn = model(x, return_attn=True)
        assert out.shape == (1, 10)
        assert attn is not None

    def test_vit_step5_no_attention(self) -> None:
        """ViT Step5 without return_attn should return None for attn."""
        model = VisionTransformerStep5(
            patch_size=7, d_model=64, num_heads=2, num_layers=1,
            use_rope=False,
        )
        x = torch.randn(1, 1, 28, 28)
        out, attn = model(x, return_attn=False)
        assert out.shape == (1, 10)
        assert attn is None
