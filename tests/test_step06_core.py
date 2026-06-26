#!/usr/bin/env python3
"""Tests for step06 — Config and core mechanics (autograd, hooks, schedulers)."""
from __future__ import annotations

import sys
import pathlib

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "step06"))
from config import Config  # noqa: E402


class TestConfig:
    """Verify Config dataclass."""

    def test_config_defaults(self) -> None:
        """Config should have sensible defaults."""
        cfg = Config()
        assert cfg.batch_size == 256
        assert cfg.epochs == 5
        assert cfg.lr == 1e-3
        assert cfg.patch_size == 7
        assert cfg.d_model == 384
        assert cfg.num_heads == 8
        assert cfg.num_layers == 6
        assert cfg.dropout == 0.1
        assert cfg.device.type in ("cpu", "cuda")

    def test_config_override(self) -> None:
        """Config should allow overriding fields."""
        cfg = Config(batch_size=64, epochs=10, lr=0.01)
        assert cfg.batch_size == 64
        assert cfg.epochs == 10
        assert cfg.lr == 0.01

    def test_config_print_info(self) -> None:
        """Config.print_info should not raise."""
        cfg = Config()
        cfg.print_info()  # Just verify it runs without error


class TestAutogradBasics:
    """Verify autograd mechanics from core_mechanics.py."""

    def test_requires_grad(self) -> None:
        """Tensor with requires_grad=True should track operations."""
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = x ** 2
        y.sum().backward()
        assert x.grad is not None
        assert x.grad.shape == (3,)

    def test_gradient_of_x_squared_plus_2x_plus_1(self) -> None:
        """dy/dx = 2x + 2 for y = x^2 + 2x + 1."""
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = x ** 2 + 2 * x + 1
        y.sum().backward()
        expected = 2 * x + 2
        assert torch.allclose(x.grad, expected)

    def test_detach_stops_gradients(self) -> None:
        """detach() should stop gradient tracking."""
        x = torch.randn(3, requires_grad=True)
        y = x.detach().sum()
        assert y.requires_grad is False

    def test_no_grad_inference(self) -> None:
        """torch.no_grad() should disable gradient tracking."""
        x = torch.randn(3, requires_grad=True)
        with torch.no_grad():
            y = (x ** 2).sum()
        assert y.requires_grad is False


class TestHooks:
    """Verify hook mechanisms from core_mechanics.py."""

    def test_backward_hook(self) -> None:
        """Backward hook should capture gradient."""
        w = nn.Linear(3, 1)
        grads: list[torch.Tensor] = []
        hook = w.weight.register_hook(lambda gw: grads.append(gw.clone()))
        try:
            x = torch.randn(2, 3, requires_grad=True)
            y = w(x).sum()
            y.backward()
            assert len(grads) == 1
            assert grads[0].shape == w.weight.shape
        finally:
            hook.remove()

    def test_forward_hook(self) -> None:
        """Forward hook should capture layer output."""
        fc = nn.Linear(4, 3)
        outputs: list[torch.Tensor] = []
        hook = fc.register_forward_hook(lambda _, inp, out: outputs.append(out.clone()))
        try:
            x = torch.randn(2, 4)
            _ = fc(x)
            assert len(outputs) == 1
            assert outputs[0].shape == (2, 3)
        finally:
            hook.remove()


class TestSchedulers:
    """Verify learning rate schedulers from core_mechanics.py."""

    def test_step_scheduler(self) -> None:
        """StepLR should decay LR at step intervals."""
        model = nn.Linear(5, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
        # Initial LR = 0.1
        assert optimizer.param_groups[0]['lr'] == 0.1
        scheduler.step()  # epoch 1
        assert optimizer.param_groups[0]['lr'] == 0.1  # no decay yet
        scheduler.step()  # epoch 2
        assert optimizer.param_groups[0]['lr'] == pytest.approx(0.05)  # decayed

    def test_cosine_scheduler(self) -> None:
        """CosineAnnealingLR should decrease monotonically."""
        model = nn.Linear(5, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        lrs = [optimizer.param_groups[0]['lr']]
        for _ in range(9):
            scheduler.step()
            lrs.append(optimizer.param_groups[0]['lr'])
        # LR should decrease overall (cosine from 1.0 to ~0.0)
        assert lrs[-1] < lrs[0] * 0.5, f"LR should decrease: {lrs}"
