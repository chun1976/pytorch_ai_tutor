# train.py
from __future__ import annotations

import argparse
from typing import Any

from utils import Trainer, get_device

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


class MLP(nn.Module):
    """Multi-layer perceptron for MNIST classification."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MLP on MNIST")
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    args: Any = parser.parse_args()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = torchvision.datasets.MNIST(
        './data', train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.MNIST(
        './data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=1000, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model = MLP()
    trainer = Trainer(model, train_loader, test_loader, args)

    best_acc: float = 0.0
    for epoch in range(trainer.start_epoch, args.epochs + 1):
        trainer.train_one_epoch(epoch)
        acc = trainer.test(epoch)
        trainer.save_checkpoint(epoch)
        if acc > best_acc:
            best_acc = acc
            trainer.save_checkpoint(epoch, is_best=True)

    print(f"Training finished! Best accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
