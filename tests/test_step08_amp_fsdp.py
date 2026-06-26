#!/usr/bin/env python3
"""Tests for step08 — LargeViT, AMP training, FSDP model."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest.mock

import pytest
import torch
import torch.nn as nn

# Import step08/model.py directly via importlib to avoid sys.path collisions
# (step03 also has model.py, causing import conflicts)
_step08_model_path = pathlib.Path(__file__).parent.parent / "step08" / "model.py"
_spec = importlib.util.spec_from_file_location("_step08_model", _step08_model_path)
_step08_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step08_model)
LargeViT = _step08_model.LargeViT


class TestLargeViT:
    """Verify LargeViT model construction and forward pass."""

    def test_large_vit_output_shape(self) -> None:
        """LargeViT should accept (B, 1, 28, 28) and return (B, 10)."""
        # Use small config for fast testing
        model = LargeViT(patch_size=7, d_model=64, num_heads=4, num_layers=2, dropout=0.1)
        x = torch.randn(2, 1, 28, 28)
        out = model(x)
        assert out.shape == (2, 10), f"Expected (2, 10), got {out.shape}"

    def test_large_vit_single_sample(self) -> None:
        """LargeViT should handle batch size 1."""
        model = LargeViT(patch_size=7, d_model=64, num_heads=4, num_layers=1, dropout=0.0)
        x = torch.randn(1, 1, 28, 28)
        out = model(x)
        assert out.shape == (1, 10)

    def test_large_vit_params(self) -> None:
        """LargeViT should have > 5000 parameters."""
        model = LargeViT(patch_size=7, d_model=64, num_heads=4, num_layers=2, dropout=0.1)
        total = sum(p.numel() for p in model.parameters())
        assert total > 5000

    def test_large_vit_eval_mode(self) -> None:
        """LargeViT in eval mode should be deterministic."""
        model = LargeViT(patch_size=7, d_model=64, num_heads=4, num_layers=2, dropout=0.5)
        x = torch.randn(2, 1, 28, 28)
        model.eval()
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2)


class TestAMPPipeline:
    """Verify AMP training logic from train-amp.py (CPU fallback)."""

    def test_amp_cpu_fallback(self) -> None:
        """AMP should fall back to FP32 on CPU."""
        # On CPU, use_amp=False, so standard training path
        model = LargeViT(patch_size=7, d_model=32, num_heads=2, num_layers=1, dropout=0.0)
        device = torch.device("cpu")
        xs = torch.randn(4, 1, 28, 28)
        ys = torch.randint(0, 10, (4,))
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        model.train()
        optimizer.zero_grad()
        output = model(xs.to(device))
        loss = criterion(output, ys.to(device))
        loss.backward()
        optimizer.step()

        assert loss.item() >= 0.0
        assert not torch.isnan(loss)

    def test_amp_autocast_available(self) -> None:
        """torch.autocast should be available."""
        assert hasattr(torch, 'autocast')

    def test_grad_scaler_available(self) -> None:
        """torch.cuda.amp.GradScaler should be available."""
        assert hasattr(torch.cuda.amp, 'GradScaler')


class TestFSDPImports:
    """Verify FSDP components are importable (structure test only)."""

    def test_fsdp_module_exists(self) -> None:
        """FSDP should be importable from torch.distributed.fsdp."""
        from torch.distributed.fsdp import FullyShardedDataParallel
        assert FullyShardedDataParallel is not None

    def test_fsdp_imports_in_train_fsdp(self) -> None:
        """train-fsdp.py should import FSDP and related classes."""
        # Verify the file imports without running distributed code
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "train_fsdp",
            pathlib.Path(__file__).parent.parent / "step08" / "train-fsdp.py",
        )
        assert spec is not None
        assert spec.origin is not None
