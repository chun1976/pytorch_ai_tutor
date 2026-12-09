# utils.py
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer:
    """Training loop with TensorBoard logging and checkpoint management."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        args: Any | None = None,
    ) -> None:
        self.model = model.to(get_device())
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.args = args
        self.criterion: torch.nn.Module = torch.nn.CrossEntropyLoss()
        lr = args.lr if args else 1e-3
        self.optimizer: torch.optim.Optimizer = torch.optim.Adam(
            model.parameters(), lr=lr
        )
        self.start_epoch: int = 1
        self.best_acc: float = 0.0

        # TensorBoard
        log_dir = Path("logs") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.writer: SummaryWriter = SummaryWriter(str(log_dir))
        print(f"TensorBoard: tensorboard --logdir={log_dir.parent}")

        # 自动加载最新 checkpoint
        ckpt_path = Path("checkpoints") / "latest.pt"
        if ckpt_path.exists():
            self.load_checkpoint(ckpt_path)

    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        state: dict[str, Any] = {
            'epoch': epoch,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        latest_path = Path("checkpoints/latest.pt")
        latest_path.parent.mkdir(exist_ok=True)
        torch.save(state, latest_path)
        if is_best:
            torch.save(state, Path("checkpoints/best.pt"))

    def load_checkpoint(self, path: Path | str) -> None:
        state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.start_epoch = state['epoch'] + 1
        print(f"Loaded checkpoint from epoch {state['epoch']}")

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss: float = 0.0
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(get_device()), target.to(get_device())

            self.optimizer.zero_grad()
            logits, _ = self.model(data)
            output = logits
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            if batch_idx % 100 == 0:
                print(
                    f"Train Epoch: {epoch} "
                    f"[{batch_idx * len(data)}/{len(self.train_loader.dataset)}] "
                    f"Loss: {loss.item():.6f}"
                )

        avg_loss = total_loss / len(self.train_loader)
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        return avg_loss

    def test(self, epoch: int) -> float:
        self.model.eval()
        correct: int = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(get_device()), target.to(get_device())
                output, _ = self.model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        acc = 100.0 * correct / len(self.test_loader.dataset)
        print(f"\nTest Accuracy: {correct}/{len(self.test_loader.dataset)} ({acc:.2f}%)\n")
        self.writer.add_scalar("Accuracy/test", acc, epoch)
        return acc

    def run(self, epochs: int | None = None) -> None:
        """完整训练流程。"""
        n_epochs = epochs or (self.args.epochs if self.args else 15)
        for epoch in range(1, n_epochs + 1):
            avg_loss = self.train_one_epoch(epoch)
            acc = self.test(epoch)
            self.save_checkpoint(epoch)
            if acc > self.best_acc:
                self.best_acc = acc
                self.save_checkpoint(epoch, is_best=True)
        print(f"\n训练完成！最佳测试准确率: {self.best_acc:.2f}%")
