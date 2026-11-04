"""
Basic tests for step02 Trainer class.

These tests verify:
1. Trainer instantiation
2. Checkpoint save / load round-trip
3. Single epoch training produces valid loss
"""
from __future__ import annotations

import sys
import pathlib

import pytest
import torch

# Add step02 to path so we can import utils
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "step02"))

from utils import Trainer, get_device  # noqa: E402


class Args:
    """Simple namespace with the attributes Trainer expects."""
    lr: float = 1e-3


class TestTrainerInit:
    """Test that the Trainer class can be instantiated correctly."""

    def test_trainer_instantiation(
        self,
        dummy_model: torch.nn.Module,
        mnist_train_loader: torch.utils.data.DataLoader,
        mnist_test_loader: torch.utils.data.DataLoader,
        tmp_path: pathlib.Path,
    ) -> None:
        """Verify Trainer class instantiation."""
        (tmp_path / "checkpoints").mkdir(exist_ok=True)
        trainer = Trainer(
            dummy_model, mnist_train_loader, mnist_test_loader, Args(),
            checkpoint_dir=tmp_path / "checkpoints",
        )
        assert trainer.model is not None
        assert trainer.optimizer is not None
        assert trainer.start_epoch == 1


class TestTrainerCheckpoint:
    """Test checkpoint save and load round-trip."""

    def test_save_load_checkpoint(
        self,
        dummy_model: torch.nn.Module,
        mnist_train_loader: torch.utils.data.DataLoader,
        mnist_test_loader: torch.utils.data.DataLoader,
        temp_checkpoint_dir: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Save to temp dir, load, verify state matches."""
        # Monkey-patch get_device to always return CPU for tests
        import utils as utils_mod

        def fake_get_device() -> torch.device:
            return torch.device("cpu")

        monkeypatch.setattr(utils_mod, "get_device", fake_get_device)

        trainer = Trainer(
            dummy_model, mnist_train_loader, mnist_test_loader, Args(),
            checkpoint_dir=temp_checkpoint_dir,
        )
        original_state = {k: v.clone() for k, v in trainer.model.state_dict().items()}

        # Save checkpoint at epoch 5
        trainer.save_checkpoint(5)

        # Create new trainer and load
        trainer2 = Trainer(
            dummy_model, mnist_train_loader, mnist_test_loader, Args(),
            checkpoint_dir=temp_checkpoint_dir,
        )
        trainer2.load_checkpoint(temp_checkpoint_dir / "latest.pt")

        # State dicts should match
        for key in sorted(original_state.keys()):
            assert torch.allclose(
                original_state[key], trainer2.model.state_dict()[key]
            ), f"State mismatch on key {key}"


class TestTrainerSingleEpoch:
    """Test that a single training epoch returns a finite loss."""

    def test_trainer_single_epoch(
        self,
        dummy_model: torch.nn.Module,
        mnist_train_loader: torch.utils.data.DataLoader,
        mnist_test_loader: torch.utils.data.DataLoader,
        tmp_path: pathlib.Path,
    ) -> None:
        """Run 1 epoch, verify loss is a finite float."""
        (tmp_path / "checkpoints").mkdir(exist_ok=True)
        trainer = Trainer(
            dummy_model, mnist_train_loader, mnist_test_loader, Args(),
            checkpoint_dir=tmp_path / "checkpoints",
        )
        loss = trainer.train_one_epoch(1)

        assert isinstance(loss, float), f"Expected float loss, got {type(loss)}"
        assert not (loss != loss), "Loss is NaN"
        assert loss > 0, "Expected positive loss"
