#!/usr/bin/env python3
"""Tests for step02/utils.py — Trainer class and checkpoint management."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest.mock
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

# Mock tensorboard completely — it's not installed in the venv
# We need to mock torch.utils.tensorboard so utils.py can import it
_mock_tb = types.ModuleType("tensorboard")
_mock_tb.__version__ = "1.15.0"
_mock_summary = types.ModuleType("tensorboard.summary")
_mock_writer = types.ModuleType("tensorboard.summary.writer")
_mock_compat = types.ModuleType("tensorboard.compat")
_mock_compat_proto = types.ModuleType("tensorboard.compat.proto")

sys.modules["tensorboard"] = _mock_tb
sys.modules["tensorboard.summary"] = _mock_summary
sys.modules["tensorboard.summary.writer"] = _mock_writer
sys.modules["tensorboard.compat"] = _mock_compat
sys.modules["tensorboard.compat.proto"] = _mock_compat_proto

# Also mock at torch.utils.tensorboard level
_mock_torch_tb = types.ModuleType("torch.utils.tensorboard")
_mock_summary_writer = types.ModuleType("torch.utils.tensorboard.summary")
_mock_writer_class = MagicMock()
_mock_writer_instance = MagicMock()
_mock_writer_instance.add_scalar = MagicMock()
_mock_writer_class.return_value = _mock_writer_instance
_mock_torch_tb.SummaryWriter = _mock_writer_class
sys.modules["torch.utils.tensorboard"] = _mock_torch_tb

# Load step02/utils.py directly via importlib
_step02_path = pathlib.Path(__file__).parent.parent / "step02" / "utils.py"
_spec = importlib.util.spec_from_file_location("_step02_utils", _step02_path)
_step02_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step02_mod)
Trainer = _step02_mod.Trainer
get_device = _step02_mod.get_device


class TestGetDevice:
    """Verify get_device returns a valid torch.device."""

    def test_returns_cpu_or_cuda(self) -> None:
        device = get_device()
        assert device.type in ("cpu", "cuda")
        assert isinstance(device, torch.device)


class TestTrainer:
    """Verify Trainer initialization, checkpoint, and training."""

    @pytest.fixture
    def mock_args(self) -> MagicMock:
        args = MagicMock()
        args.lr = 0.001
        args.batch_size = 128
        args.epochs = 10
        return args

    @pytest.fixture
    def mock_loaders(self) -> tuple:
        """Create tiny dummy DataLoaders (no MNIST download needed)."""
        from torch.utils.data import DataLoader, TensorDataset
        xs = torch.randn(16, 784)
        ys = torch.randint(0, 10, (16,))
        ds = TensorDataset(xs, ys)
        train_loader = DataLoader(ds, batch_size=8)
        test_loader = DataLoader(ds, batch_size=8)
        return train_loader, test_loader

    @pytest.fixture
    def trainer(self, mock_args, mock_loaders, tmp_path) -> Trainer:
        """Create a Trainer with a dummy MLP."""
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        train_loader, test_loader = mock_loaders
        with tempfile.TemporaryDirectory() as td:
            old_cwd = pathlib.Path.cwd()
            (pathlib.Path(td) / "logs").mkdir()
            (pathlib.Path(td) / "checkpoints").mkdir()
            import os
            os.chdir(td)
            try:
                t = Trainer(model, train_loader, test_loader, mock_args)
                yield t
            finally:
                os.chdir(old_cwd)

    def test_trainer_init(self, trainer: Trainer) -> None:
        """Trainer should initialize with model, loaders, optimizer, criterion."""
        assert trainer.model is not None
        assert trainer.train_loader is not None
        assert trainer.test_loader is not None
        assert trainer.criterion is not None
        assert trainer.optimizer is not None
        assert trainer.start_epoch == 1

    def test_save_load_checkpoint(self, trainer: Trainer, tmp_path: pathlib.Path) -> None:
        """Save and load checkpoint should restore state."""
        trainer.save_checkpoint(epoch=5)
        ckpt_path = pathlib.Path("checkpoints/latest.pt")
        assert ckpt_path.exists(), "Checkpoint file should exist"

        model2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        args2 = MagicMock()
        args2.lr = 0.001
        trainer2 = Trainer(model2, trainer.train_loader, trainer.test_loader, args2)
        trainer2.load_checkpoint(ckpt_path)
        assert trainer2.start_epoch == 6, f"Expected epoch 6, got {trainer2.start_epoch}"

    def test_train_one_epoch_returns_loss(self, trainer: Trainer) -> None:
        """train_one_epoch should return average loss."""
        loss = trainer.train_one_epoch(epoch=1)
        assert isinstance(loss, float)
        assert loss >= 0.0, "Loss should be non-negative"

    def test_test_returns_accuracy(self, trainer: Trainer) -> None:
        """test should return accuracy as percentage."""
        acc = trainer.test(epoch=1)
        assert isinstance(acc, float)
        assert 0.0 <= acc <= 100.0, f"Accuracy should be 0-100%, got {acc}"

    def test_save_best_checkpoint(self, trainer: Trainer) -> None:
        """Saving with is_best=True should create best.pt."""
        trainer.save_checkpoint(epoch=1, is_best=True)
        best_path = pathlib.Path("checkpoints/best.pt")
        assert best_path.exists(), "best.pt should exist when is_best=True"
