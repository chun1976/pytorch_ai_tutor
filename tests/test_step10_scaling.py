#!/usr/bin/env python3
"""Tests for step10/model.py — ScalableVisionTransformer architecture."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import torch
import torch.nn as nn

# Import step10/model.py directly via importlib
_step10_path = pathlib.Path(__file__).parent.parent / "step10" / "model.py"
_spec = importlib.util.spec_from_file_location("_step10_model", _step10_path)
_step10_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step10_mod)

ScalableVisionTransformer = _step10_mod.ScalableVisionTransformer
compute_training_flops = _step10_mod.compute_training_flops


class TestScalableVisionTransformer:
    """Verify scalable ViT model construction and forward pass."""

    def test_model_default_config(self) -> None:
        """Default config produces correct output shape."""
        model = ScalableVisionTransformer(d_model=64, num_heads=4, num_layers=2)
        x = torch.randn(2, 1, 28, 28)
        out = model(x)
        assert out.shape == (2, 10), f"Expected (2, 10), got {out.shape}"

    def test_model_tiny_config(self) -> None:
        """Tiny model handles single sample."""
        model = ScalableVisionTransformer(d_model=32, num_heads=2, num_layers=1, d_ff=128)
        x = torch.randn(1, 1, 28, 28)
        out = model(x)
        assert out.shape == (1, 10)

    def test_model_param_count(self) -> None:
        """Param count is positive and increases with model size."""
        tiny = ScalableVisionTransformer(d_model=32, num_heads=2, num_layers=1, d_ff=128)
        big = ScalableVisionTransformer(d_model=128, num_heads=8, num_layers=4, d_ff=512)

        tiny_params = tiny.param_count()
        big_params = big.param_count()

        assert tiny_params > 0, "Param count must be positive"
        assert big_params > tiny_params, "Bigger model should have more params"
        assert tiny_params < 50000, f"Tiny model too large: {tiny_params}"
        assert big_params > tiny_params * 3, "Big model should be significantly larger"

    def test_model_forward_eval(self) -> None:
        """Eval mode should be deterministic."""
        model = ScalableVisionTransformer(d_model=64, num_heads=4, num_layers=2)
        x = torch.randn(2, 1, 28, 28)
        model.eval()
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2), "Eval mode should be deterministic"

    def test_model_different_patch_sizes(self) -> None:
        """Different patch sizes should work."""
        for patch_size in [4, 7]:
            model = ScalableVisionTransformer(patch_size=patch_size, d_model=64, num_heads=4, num_layers=2)
            x = torch.randn(2, 1, 28, 28)
            out = model(x)
            assert out.shape == (2, 10), f"patch_size={patch_size} failed"

    def test_model_flops_estimation(self) -> None:
        """FLOPs estimation should be positive and scale with model size."""
        tiny = ScalableVisionTransformer(d_model=32, num_heads=2, num_layers=1, d_ff=128)
        big = ScalableVisionTransformer(d_model=128, num_heads=8, num_layers=4, d_ff=512)

        tiny_flops = tiny.flops_per_sample()
        big_flops = big.flops_per_sample()

        assert tiny_flops > 0
        assert big_flops > tiny_flops
        assert isinstance(tiny_flops, int)

    def test_compute_training_flops(self) -> None:
        """Training FLOPs calculation should work."""
        model = ScalableVisionTransformer(d_model=64, num_heads=4, num_layers=2)
        total_flops = compute_training_flops(model, seq_len=16, num_tokens=1000)
        assert total_flops > 0
        assert isinstance(total_flops, int)

    def test_model_gradient_flow(self) -> None:
        """Gradients should flow through the model."""
        model = ScalableVisionTransformer(d_model=64, num_heads=4, num_layers=2)
        x = torch.randn(4, 1, 28, 28)
        y = model(x)
        loss = y.sum()
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"Gradient missing for {name}"
            assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"

    def test_model_custom_num_classes(self) -> None:
        """Custom num_classes should change output dimension."""
        model = ScalableVisionTransformer(d_model=32, num_heads=2, num_layers=1, num_classes=5)
        x = torch.randn(2, 1, 28, 28)
        out = model(x)
        assert out.shape == (2, 5), f"Expected (2, 5), got {out.shape}"
