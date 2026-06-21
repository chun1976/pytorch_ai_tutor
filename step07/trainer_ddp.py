from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.parallel
from torch.utils.data import DataLoader
from pathlib import Path

from config import Config
from model import VisionTransformer


class DDPTrainer:
    """DDP-aware trainer that handles rank-0 guards and checkpoint management."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        config: Config,
        rank: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.rank = rank
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=1e-4
        )
        self.best_acc = 0.0

        if rank == 0:
            # Count params from unwrapped model
            unwrap = model.module if hasattr(model, "module") else model
            param_count = sum(p.numel() for p in unwrap.parameters())
            print(f"Model parameters: {param_count:,}")
            print(f"\n开始 DDP 训练 {config.epochs} epochs...\n")

    def train_one_epoch(self, epoch: int, sampler: torch.utils.data.distributed.DistributedSampler | None) -> tuple[float, float]:
        """Train one epoch. Returns (avg_loss, accuracy)."""
        if sampler is not None:
            sampler.set_epoch(epoch)

        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += len(data)

        avg_loss = total_loss / len(self.train_loader)
        train_acc = correct / total
        return avg_loss, train_acc

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float]:
        """Evaluate on test set. Returns (test_loss, test_accuracy). Rank 0 only."""
        if self.rank != 0:
            return 0.0, 0.0

        self.model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0.0

        for data, target in self.test_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            test_loss += self.criterion(output, target).item()
            pred = output.argmax(dim=1)
            test_correct += pred.eq(target).sum().item()
            test_total += len(data)

        test_acc = test_correct / test_total
        avg_test_loss = test_loss / len(self.test_loader)
        return avg_test_loss, test_acc

    def save_checkpoint(self, epoch: int, test_acc: float) -> None:
        """Save checkpoint. Only rank 0 writes files."""
        if self.rank != 0:
            return

        unwrap = self.model.module if hasattr(self.model, "module") else self.model
        state = {
            "epoch": epoch,
            "model_state_dict": unwrap.state_dict(),
            "test_acc": test_acc,
        }

        ckpt_dir = Path("checkpoints")
        ckpt_dir.mkdir(exist_ok=True)
        torch.save(state, ckpt_dir / "latest_ddp.pth")

        if test_acc > self.best_acc:
            self.best_acc = test_acc
            torch.save(state, ckpt_dir / "best_ddp.pth")
            print(f"  -> New best accuracy: {self.best_acc*100:.2f}%")

    def run(self, sampler: torch.utils.data.distributed.DistributedSampler | None) -> None:
        """Run full training loop."""
        for epoch in range(1, self.config.epochs + 1):
            avg_loss, train_acc = self.train_one_epoch(epoch, sampler)

            test_loss, test_acc = self.evaluate()

            if self.rank == 0:
                print(
                    f"Epoch {epoch:2d} | Train Loss: {avg_loss:.4f} Acc: {train_acc*100:.1f}% | "
                    f"Test Loss: {test_loss:.4f} Acc: {test_acc*100:.1f}%"
                )
                self.save_checkpoint(epoch, test_acc)

        if self.rank == 0:
            print(f"\n最佳测试准确率: {self.best_acc*100:.2f}%")
