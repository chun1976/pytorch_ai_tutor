#!/usr/bin/env python3
"""
Step 09 - Gradient Accumulation Trainer
========================================
模拟大 batch 训练的梯度累加器。

在显存有限的情况下，将一个大 batch 拆成多个 micro-batches，
梯度累加后再更新参数，实现等效于大 batch 的训练效果。

梯度累加的核心思想：
    1. 将 batch_size 拆分为 micro_batch_size × num_accumulation_steps
    2. 每个 micro-batch 计算 loss 并 backward
    3. 梯度累加（不清零）
    4. 每 accumulation_steps 步执行一次 optimizer.step() + zero_grad()

参考：
- "Training GPT-style models with limited GPU memory"
- PyTorch gradient accumulation best practices
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Optional


class GradientAccumulationTrainer:
    """带有梯度累加的训练器。

    支持混合精度训练（AMP）和梯度裁剪。
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module | None = None,
        accumulation_steps: int = 4,
        max_grad_norm: float = 1.0,
        use_amp: bool = False,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.accumulation_steps = accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.use_amp = use_amp

        # 内部计数器
        self._accum_count: int = 0
        self._step_count: int = 0

        if use_amp:
            self.scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None
        else:
            self.scaler = None

    def _micro_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """执行单个 micro-step。

        Args:
            batch: (input_ids, labels) 元组。

        Returns:
            当前 micro-batch 的 loss。
        """
        input_ids, labels = batch

        if self.scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = self.model(input_ids)
                loss = self.criterion(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                )
            self.scaler.scale(loss / self.accumulation_steps).backward()
        else:
            logits = self.model(input_ids)
            loss = self.criterion(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
            loss = loss / self.accumulation_steps
            loss.backward()

        return loss.item() * self.accumulation_steps  # 还原 loss 尺度

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """训练一个 epoch。

        Returns:
            {'loss': avg_loss, 'step_count': steps}.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in self.train_loader:
            loss = self._micro_step(batch)
            total_loss += loss
            self._accum_count += 1

            if self._accum_count % self.accumulation_steps == 0:
                # 梯度裁剪
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )

                # 参数更新
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                self._step_count += 1
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        print(
            f"Epoch [{epoch}] Step {self._step_count} | "
            f"Loss: {avg_loss:.4f} | "
            f"Accumulation steps: {self.accumulation_steps}"
        )

        return {
            "loss": avg_loss,
            "step_count": self._step_count,
            "num_batches": num_batches,
        }

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> float:
        """验证模型性能。

        Returns:
            Accuracy (0-100)。
        """
        self.model.eval()
        correct = 0
        total = 0

        for batch in val_loader:
            input_ids, labels = batch
            logits = self.model(input_ids)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()

        acc = 100.0 * correct / max(total, 1)
        print(f"  Evaluation: Accuracy: {acc:.2f}% ({correct}/{total})")
        return acc


class DummyTextDataset(Dataset):
    """用于演示的简单文本数据集。"""

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 128,
        vocab_size: int = 1000,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (input_ids, labels) 对。"""
        input_ids = torch.randint(0, self.vocab_size, (self.seq_len,))
        labels = torch.randint(0, self.vocab_size, (self.seq_len,))
        return input_ids, labels


def demo_gradient_accumulation() -> None:
    """演示梯度累加训练器。"""
    print("=" * 60)
    print("Gradient Accumulation Demo")
    print("=" * 60)

    # 设置
    batch_size = 8
    micro_batch_size = 2
    accumulation_steps = batch_size // micro_batch_size  # = 4
    seq_len = 64
    vocab_size = 500
    hidden_dim = 256
    n_layers = 4
    n_heads = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Batch: {batch_size}  |  Micro-batch: {micro_batch_size}  |  Accum steps: {accumulation_steps}")

    # 简单 transformer 模型
    class SimpleModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * 4,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.head = nn.Linear(hidden_dim, vocab_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.embed(x)
            x = self.transformer(x)
            return self.head(x)

    model = SimpleModel().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # 数据
    train_dataset = DummyTextDataset(num_samples=200, seq_len=seq_len, vocab_size=vocab_size)
    train_loader = DataLoader(
        train_dataset, batch_size=micro_batch_size, shuffle=True,
    )

    # 训练器
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    trainer = GradientAccumulationTrainer(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        accumulation_steps=accumulation_steps,
        max_grad_norm=1.0,
        use_amp=False,
    )

    # 训练几个 epoch
    for epoch in range(1, 4):
        stats = trainer.train_epoch(epoch)

    print("\n" + "=" * 60)
    print("Gradient accumulation demo completed!")


if __name__ == "__main__":
    demo_gradient_accumulation()
