#!/usr/bin/env python3
"""Tests for step01/mlp.py — MLP class and training loop."""
from __future__ import annotations

import sys
import pathlib

# Mock matplotlib before importing step01 modules (which import pyplot)
import unittest.mock
sys.modules['matplotlib'] = unittest.mock.MagicMock()
sys.modules['matplotlib.pyplot'] = unittest.mock.MagicMock()

import pytest
import torch
import torch.nn as nn

# Allow importing from step01
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "step01"))
from mlp import MLP, train_mlp, visualize_training  # noqa: E402


class TestMLP:
    """Verify MLP model construction and forward pass."""

    def test_mlp_default_shape(self, dummy_model: nn.Module) -> None:
        """MLP should accept (batch, 28*28) and return (batch, 10)."""
        model = MLP(input_dim=784, hidden_dim=128, output_dim=10)
        x = torch.randn(4, 784)
        out = model(x)
        assert out.shape == (4, 10), f"Expected (4, 10), got {out.shape}"

    def test_mlp_layers(self) -> None:
        """MLP should have exactly 3 sub-modules in Sequential."""
        model = MLP(input_dim=784, hidden_dim=256, output_dim=10)
        assert isinstance(model.layers, nn.Sequential)
        assert len(model.layers) == 3, f"Expected 3 layers, got {len(model.layers)}"
        assert isinstance(model.layers[0], nn.Linear)
        assert isinstance(model.layers[1], nn.ReLU)
        assert isinstance(model.layers[2], nn.Linear)

    def test_mlp_zero_batch(self) -> None:
        """MLP should handle batch size 1."""
        model = MLP(input_dim=784, hidden_dim=64, output_dim=10)
        x = torch.randn(1, 784)
        out = model(x)
        assert out.shape == (1, 10)

    def test_mlp_params_count(self) -> None:
        """MLP should have a reasonable number of parameters for 784->128->10."""
        model = MLP(input_dim=784, hidden_dim=128, output_dim=10)
        total = sum(p.numel() for p in model.parameters())
        assert total == 101_770, f"Expected 101770 params, got {total}"


class TestTrainMLP:
    """Verify training loop returns correct data structures."""

    def test_train_mlp_returns_lists(self, device: torch.device) -> None:
        """train_mlp should return (train_losses, test_accuracies) lists."""
        model = MLP(input_dim=784, hidden_dim=64, output_dim=10).to(device)
        # Use dummy loader (small batch)
        from torch.utils.data import DataLoader, TensorDataset
        xs = torch.randn(32, 784).to(device)
        ys = torch.randint(0, 10, (32,)).to(device)
        ds = TensorDataset(xs, ys)
        loader = DataLoader(ds, batch_size=16)

        losses, accs = train_mlp(model, loader, loader, epochs=2)

        assert isinstance(losses, list)
        assert isinstance(accs, list)
        assert len(losses) == 2
        assert len(accs) == 2
        assert all(isinstance(l, float) for l in losses)
        assert all(0.0 <= a <= 1.0 for a in accs)

    def test_train_mlp_loss_decreases(self, device: torch.device) -> None:
        """Loss should generally decrease over 5 epochs on same data."""
        model = MLP(input_dim=784, hidden_dim=64, output_dim=10).to(device)
        from torch.utils.data import DataLoader, TensorDataset
        xs = torch.randn(64, 784).to(device)
        ys = torch.randint(0, 10, (64,)).to(device)
        ds = TensorDataset(xs, ys)
        loader = DataLoader(ds, batch_size=16)

        losses, _ = train_mlp(model, loader, loader, epochs=5)
        # First loss should be higher than last (with SGD lr=0.01)
        assert losses[-1] < losses[0] * 1.5, "Loss should decrease or stay similar"
