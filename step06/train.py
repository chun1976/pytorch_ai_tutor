from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config


# ------------------- 4. 训练控制器（Trainer） -------------------
class ViTTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        config: Config,
    ) -> None:
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config

        self.criterion: nn.Module = nn.CrossEntropyLoss()
        self.optimizer: optim.Optimizer = optim.Adam(
            self.model.parameters(), lr=config.lr
        )

        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss: float = 0.0
        for data, target in self.train_loader:
            data, target = data.to(self.config.device), target.to(self.config.device)

            self.optimizer.zero_grad()
            logits, _ = self.model(data)
            loss = self.criterion(logits, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(self.train_loader)
        print(f"Epoch [{epoch}/{self.config.epochs}] - Loss: {avg_loss:.4f}")
        return avg_loss

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        correct: int = 0
        total: int = 0
        for data, target in self.test_loader:
            data, target = data.to(self.config.device), target.to(self.config.device)
            logits, _ = self.model(data)
            pred = logits.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)

        acc = 100.0 * correct / total
        print(f"Test Accuracy: {acc:.2f}%")
        return acc

    def run(self) -> None:
        for epoch in range(1, self.config.epochs + 1):
            self.train_one_epoch(epoch)
            self.evaluate()
