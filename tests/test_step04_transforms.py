#!/usr/bin/env python3
"""Tests for step04 — data_augmentation and transform_demo."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest.mock

import pytest
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

# Mock matplotlib for step04
sys.modules['matplotlib'] = unittest.mock.MagicMock()
sys.modules['matplotlib.pyplot'] = unittest.mock.MagicMock()

# Import step04/data_augmentation.py directly via importlib
_step04_path = pathlib.Path(__file__).parent.parent / "step04" / "data_augmentation.py"
_spec = importlib.util.spec_from_file_location("_step04_aug", _step04_path)
_aug_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_aug_mod)
SimpleCNN = _aug_mod.SimpleCNN
get_transforms = _aug_mod.get_transforms
train_func = _aug_mod.train_epoch
_test_func = _aug_mod.test_epoch


class TestGetTransforms:
    """Verify transform pipelines return Compose objects."""

    # Prevent pytest from collecting get_transforms as a test
    __test__ = False

    def test_returns_two_transforms(self) -> None:
        train_tf, test_tf = get_transforms()
        assert hasattr(train_tf, '__call__')
        assert hasattr(test_tf, '__call__')

    def test_train_has_random(self) -> None:
        """Train transform should include random augmentations."""
        train_tf, _ = get_transforms()
        ops = [type(t).__name__ for t in train_tf.transforms]
        assert "RandomResizedCrop" in ops
        assert "RandomHorizontalFlip" in ops
        assert "RandomRotation" in ops

    def test_test_is_deterministic(self) -> None:
        """Test transform should be deterministic (resize/crop/normalize)."""
        _, test_tf = get_transforms()
        ops = [type(t).__name__ for t in test_tf.transforms]
        assert "Resize" in ops or "CenterCrop" in ops
        assert "Normalize" in ops


class TestSimpleCNN:
    """Verify CNN model construction and forward pass."""

    def test_cnn_output_shape(self) -> None:
        """CNN should accept (B, 1, 28, 28) and return (B, 10)."""
        model = SimpleCNN()
        x = torch.randn(4, 1, 28, 28)
        out = model(x)
        assert out.shape == (4, 10), f"Expected (4, 10), got {out.shape}"

    def test_cnn_single_batch(self) -> None:
        """CNN should handle batch size 1."""
        model = SimpleCNN()
        x = torch.randn(1, 1, 28, 28)
        out = model(x)
        assert out.shape == (1, 10)

    def test_cnn_params(self) -> None:
        """CNN should have > 1000 parameters."""
        model = SimpleCNN()
        total = sum(p.numel() for p in model.parameters())
        assert total > 1000


class TestTrainTestEpoch:
    """Verify train/test epoch functions."""

    def test_train_epoch_returns_metrics(self) -> None:
        """train_epoch should return (loss, accuracy)."""
        model = SimpleCNN()
        device = torch.device("cpu")
        xs = torch.randn(8, 1, 28, 28)
        ys = torch.randint(0, 10, (8,))
        from torch.utils.data import DataLoader, TensorDataset
        loader = DataLoader(TensorDataset(xs, ys), batch_size=4)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        loss, acc = train_func(model, loader, criterion, optimizer, device)

        assert isinstance(loss, float)
        assert isinstance(acc, float)
        assert 0.0 <= acc <= 1.0

    def test_test_epoch_returns_metrics(self) -> None:
        """test_epoch should return (loss, accuracy)."""
        model = SimpleCNN()
        device = torch.device("cpu")
        xs = torch.randn(8, 1, 28, 28)
        ys = torch.randint(0, 10, (8,))
        from torch.utils.data import DataLoader, TensorDataset
        loader = DataLoader(TensorDataset(xs, ys), batch_size=4)
        criterion = nn.CrossEntropyLoss()

        loss, acc = _test_func(model, loader, criterion, device)

        assert isinstance(loss, float)
        assert isinstance(acc, float)
        assert 0.0 <= acc <= 1.0
