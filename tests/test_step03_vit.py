#!/usr/bin/env python3
"""Tests for step03/model.py — VisionTransformer architecture."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn as nn

# Import step03/model.py directly via importlib
_step03_path = pathlib.Path(__file__).parent.parent / "step03" / "model.py"
_spec = importlib.util.spec_from_file_location("_step03_model", _step03_path)
_step03_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step03_mod)
VisionTransformer = _step03_mod.VisionTransformer


class TestVisionTransformer:
    """Verify ViT model construction and forward pass."""

    def test_vit_default_config(self) -> None:
        """ViT forward returns (output, attn_weights_list)."""
        model = VisionTransformer(patch_size=7, d_model=128, num_heads=4, num_layers=2)
        x = torch.randn(2, 1, 28, 28)
        out, attn_list = model(x)
        assert out.shape == (2, 10), f"Expected (2, 10), got {out.shape}"
        assert isinstance(attn_list, list)
        assert len(attn_list) == 2  # one per layer

    def test_vit_smaller_batch(self) -> None:
        """ViT should handle batch size 1."""
        model = VisionTransformer(patch_size=7, d_model=64, num_heads=2, num_layers=1)
        x = torch.randn(1, 1, 28, 28)
        out, attn_list = model(x)
        assert out.shape == (1, 10)
        assert len(attn_list) == 1

    def test_vit_param_count(self) -> None:
        """ViT should have a reasonable number of parameters (>1000)."""
        model = VisionTransformer(patch_size=7, d_model=64, num_heads=2, num_layers=1)
        total = sum(p.numel() for p in model.parameters())
        assert total > 1000, f"Expected >1000 params, got {total}"

    def test_vit_forward_eval(self) -> None:
        """ViT in eval mode should produce same output with no_grad."""
        model = VisionTransformer(patch_size=7, d_model=64, num_heads=2, num_layers=1)
        x = torch.randn(2, 1, 28, 28)
        model.eval()
        with torch.no_grad():
            out1, _ = model(x)
            out2, _ = model(x)
        assert torch.allclose(out1, out2), "Eval mode should be deterministic"
