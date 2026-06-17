"""
Shared pytest fixtures for torch-ai-tutor.

Provides cached dataset loaders, dummy models, and temp checkpoint directories
usable across all step directories.
"""
from __future__ import annotations

import pathlib
import shutil
from typing import Generator

import pytest
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Fixtures – MNIST
# ---------------------------------------------------------------------------

def _mnist_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


@pytest.fixture(scope="session")
def mnist_train_loader() -> DataLoader:
    """Download MNIST once (session-scope) and return the training DataLoader."""
    dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=_mnist_transform(),
    )
    return DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)


@pytest.fixture(scope="session")
def mnist_test_loader() -> DataLoader:
    """Download MNIST once (session-scope) and return the test DataLoader."""
    dataset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=_mnist_transform(),
    )
    return DataLoader(dataset, batch_size=1000, shuffle=False, num_workers=0)


# ---------------------------------------------------------------------------
# Fixtures – CIFAR-10
# ---------------------------------------------------------------------------

def _cifar10_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


@pytest.fixture(scope="session")
def cifar10_train_loader() -> DataLoader:
    """Download CIFAR-10 once (session-scope) and return the training DataLoader."""
    dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=_cifar10_transform(),
    )
    return DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)


@pytest.fixture(scope="session")
def cifar10_test_loader() -> DataLoader:
    """Download CIFAR-10 once (session-scope) and return the test DataLoader."""
    dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=_cifar10_transform(),
    )
    return DataLoader(dataset, batch_size=1000, shuffle=False, num_workers=0)


# ---------------------------------------------------------------------------
# Fixtures – Model helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def dummy_model() -> nn.Module:
    """Return a tiny nn.Module with ~100 parameters for quick unit tests."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 16),
        nn.ReLU(),
        nn.Linear(16, 10),
    )


@pytest.fixture()
def temp_checkpoint_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a temporary checkpoints directory for save/load tests."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir


# ---------------------------------------------------------------------------
# Fixtures – Device
# ---------------------------------------------------------------------------

@pytest.fixture()
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
