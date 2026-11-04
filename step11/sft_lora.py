#!/usr/bin/env python3
"""
Step 11：SFT + LoRA 微调训练脚本
==================================
本模块实现了一个完整的监督微调（Supervised Fine-Tuning）训练流程，
使用 LoRA 低秩适配对 Decoder-only 语言模型进行指令微调。

核心功能：
- 从 JSONL 格式加载指令数据集（Alpaca 风格）
- SimpleTokenizer 分词（字符级，带特殊 token）
- Teacher forcing 损失计算（shifted targets）
- LoRA 冻结基座权重，仅微调低秩适配参数
- 训练循环：loss 记录、checkpoint 保存、进度打印
- 推理测试：生成模式验证微调效果

用法：
    # 基础训练（LoRA 微调）
    python sft_lora.py --epochs 20 --batch-size 4 --lr 1e-3 --lora-rank 4

    # 全参数微调（禁用 LoRA）
    python sft_lora.py --epochs 20 --batch-size 4 --lr 1e-3 --no-lora

    # 从检查点恢复训练
    python sft_lora.py --epochs 20 --batch-size 4 --lr 1e-3 --resume checkpoints/latest.pt

    # 训练后推理测试
    python sft_lora.py --epochs 20 --batch-size 4 --lr 1e-3 --eval-after-train
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

try:
    from model import DecoderOnlyLM, DecoderOnlyLMConfig, LoRALinear
except ImportError:
    from .model import DecoderOnlyLM, DecoderOnlyLMConfig, LoRALinear


# ============================================================
# 1. 路径常量
# ============================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DATASET_PATH = DATA_DIR / "alpaca_style.jsonl"


# ============================================================
# 2. 简易 Tokenizer（与 step09 兼容）
# ============================================================
class SimpleTokenizer:
    """简易字符级 Tokenizer（非 BPE）。

    支持：
    - 字符级分词（适用于中文/英文混合文本）
    - 特殊 token：`<unk>`, `<pad>`, `<bos>`, `<eos>`
    - encode/decode 接口
    """

    SPECIAL_TOKENS = ["<unk>", "<pad>", "<bos>", "<eos>"]

    def __init__(self, vocab_size: int = 5000) -> None:
        self.vocab_size = vocab_size
        self.vocab: dict[str, int] = {}
        self.inv_vocab: dict[int, str] = {}
        self._trained = False

    def train_char_level(self, texts: list[str]) -> None:
        """字符级训练：将所有唯一字符加入词汇表。"""
        chars: set[str] = set()
        for text in texts:
            chars.update(text)
        chars.update(self.SPECIAL_TOKENS)

        # 按字典序排序，确保确定性
        sorted_chars = sorted(chars)
        self.vocab = {ch: i for i, ch in enumerate(sorted_chars)}
        self.inv_vocab = {i: ch for ch, i in self.vocab.items()}
        self._trained = True
        print(f"[Tokenizer] 字符级分词器: 词汇表大小 = {len(self.vocab)}")

    def encode(self, text: str) -> list[int]:
        """将文本编码为 token IDs。

        Args:
            text: 输入文本

        Returns:
            token ID 列表，已添加 `<bos>` 前缀
        """
        if not self._trained:
            raise RuntimeError("Tokenizer 尚未训练，请先调用 train_char_level()")

        ids: list[int] = [self.vocab.get("<bos>", 0)]
        for ch in text:
            if ch in self.vocab:
                ids.append(self.vocab[ch])
            else:
                ids.append(self.vocab.get("<unk>", 0))
        ids.append(self.vocab.get("<eos>", 0))
        return ids

    def decode(self, ids: list[int]) -> str:
        """将 token IDs 解码为文本。

        Args:
            ids: token ID 列表

        Returns:
            解码后的文本字符串
        """
        if not self._trained:
            raise RuntimeError("Tokenizer 尚未训练")

        chars: list[str] = []
        for idx in ids:
            if idx == self.vocab.get("<bos>", 0):
                continue  # 跳过 bos
            if idx == self.vocab.get("<eos>", 0):
                break  # 遇到 eos 停止
            if idx in self.inv_vocab:
                chars.append(self.inv_vocab[idx])
        return "".join(chars)

    def vocab_size_actual(self) -> int:
        """返回实际词汇表大小。"""
        return len(self.vocab) if self._trained else self.vocab_size

    def pad_sequence(self, seqs: list[list[int]], pad_value: int = 0) -> tuple[list[list[int]], int]:
        """将多个序列填充到相同长度。

        Args:
            seqs: 序列列表
            pad_value: 填充值（默认为 0 = `<pad>`）

        Returns:
            (填充后的序列列表, 最大长度)
        """
        if not seqs:
            return seqs, 0
        max_len = max(len(s) for s in seqs)
        padded: list[list[int]] = []
        for s in seqs:
            padded.append(s + [pad_value] * (max_len - len(s)))
        return padded, max_len


# ============================================================
# 3. 指令数据集
# ============================================================
@dataclass
class InstructionSample:
    """单条指令样本。"""
    instruction: str
    input: str
    output: str

    @property
    def prompt(self) -> str:
        """构建模型输入提示（instruction + input）。"""
        if self.input:
            return f"{self.instruction}\n\n输入：{self.input}\n\n输出："
        return f"{self.instruction}\n\n输出："

    @property
    def full_text(self) -> str:
        """构建完整文本（prompt + output）。"""
        return f"{self.prompt}{self.output}"


class InstructionDataset(Dataset):
    """指令微调数据集。

    从 JSONL 文件加载 Alpaca 风格的指令-输入-输出三元组，
    使用 SimpleTokenizer 进行分词。
    """

    def __init__(
        self,
        dataset_path: Path,
        tokenizer: SimpleTokenizer,
        max_seq_len: int = 256,
    ) -> None:
        self.samples: list[InstructionSample] = []
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # 加载数据
        self._load(dataset_path)
        print(f"[Dataset] 加载了 {len(self.samples)} 条指令样本")

    def _load(self, path: Path) -> None:
        """从 JSONL 文件加载数据。"""
        if not path.exists():
            raise FileNotFoundError(f"数据集文件不存在: {path}")

        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    sample = InstructionSample(
                        instruction=data.get("instruction", ""),
                        input=data.get("input", ""),
                        output=data.get("output", ""),
                    )
                    if sample.instruction and sample.output:
                        self.samples.append(sample)
                except json.JSONDecodeError:
                    print(f"[Dataset] 警告: 第 {line_num} 行 JSON 解析失败，跳过")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """获取单个样本，返回编码后的 input/output 张量。

        Returns:
            {
                'input_ids': (T,) — 完整文本的 token IDs
                'labels': (T,) — 与 input_ids 相同的标签（teacher forcing）
                'attention_mask': (T,) — 1 表示有效 token，0 表示 padding
            }
        """
        sample = self.samples[idx]
        full_text = sample.full_text

        # 编码
        token_ids = self.tokenizer.encode(full_text)

        # 截断到 max_seq_len
        if len(token_ids) > self.max_seq_len:
            token_ids = token_ids[:self.max_seq_len]

        # 添加 padding
        pad_id = self.tokenizer.vocab.get("<pad>", 0)
        if len(token_ids) < self.max_seq_len:
            token_ids += [pad_id] * (self.max_seq_len - len(token_ids))

        input_tensor = torch.tensor(token_ids, dtype=torch.long)
        labels_tensor = input_tensor.clone()

        return {
            "input_ids": input_tensor,
            "labels": labels_tensor,
        }


# ============================================================
# 4. 训练器
# ============================================================
@dataclass
class TrainConfig:
    """训练配置。"""
    # 模型配置
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    vocab_size: int = 5025
    max_seq_len: int = 256
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.1
    apply_lora: bool = True

    # 训练配置
    epochs: int = 20
    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1

    # 数据配置
    num_workers: int = 0
    seed: int = 42

    # 输出配置
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5

    # 设备
    device: str = "cpu"

    def to_model_config(self) -> DecoderOnlyLMConfig:
        """转换为模型配置。"""
        return DecoderOnlyLMConfig(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            dropout=self.lora_dropout,   # 教学用途：与 lora_dropout 保持一致
            apply_lora=self.apply_lora,
        )


class Trainer:
    """SFT + LoRA 训练器。

    负责：
    - 模型初始化（支持 LoRA）
    - 训练循环（loss 计算、梯度更新、学习率调度）
    - 检查点保存/加载
    - 训练日志记录
    """

    def __init__(
        self,
        train_config: TrainConfig,
        dataset: InstructionDataset,
        tokenizer: SimpleTokenizer,
    ) -> None:
        self.cfg = train_config
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.device = torch.device(train_config.device)

        # checkpoint 目录：相对路径统一相对 step11/ 解析
        ckpt_dir = Path(train_config.checkpoint_dir)
        if not ckpt_dir.is_absolute():
            ckpt_dir = PROJECT_ROOT / ckpt_dir
        self.checkpoints_dir = ckpt_dir

        # 设置随机种子
        random.seed(train_config.seed)
        torch.manual_seed(train_config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(train_config.seed)

        # 创建模型
        model_cfg = train_config.to_model_config()
        self.model = DecoderOnlyLM(model_cfg).to(self.device)

        # LoRA 模式下冻结所有非 LoRA 参数
        if train_config.apply_lora:
            for name, param in self.model.named_parameters():
                if "lora" not in name.lower():
                    param.requires_grad_(False)

        # 打印模型信息
        total_params = self.model.param_count()
        trainable_params = self.model.trainable_param_count()
        lora_enabled = train_config.apply_lora

        print(f"\n{'='*60}")
        print(f"模型配置:")
        print(f"  d_model={model_cfg.d_model}, n_heads={model_cfg.n_heads}, n_layers={model_cfg.n_layers}")
        print(f"  vocab_size={model_cfg.vocab_size}, max_seq_len={model_cfg.max_seq_len}")
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数量: {trainable_params:,}")
        if lora_enabled:
            lora_ratio = trainable_params / total_params * 100
            print(f"  LoRA 可训练比例: {lora_ratio:.2f}%")
        print(f"{'='*60}\n")

        # 创建优化器
        if lora_enabled:
            # 只优化 LoRA 参数
            lora_params = self.model.get_lora_trainable_params()
            self.optimizer = AdamW(lora_params, lr=train_config.lr, weight_decay=train_config.weight_decay)
            print(f"[Optimizer] 仅优化 LoRA 参数 ({len(lora_params)} 个参数组)")
        else:
            # 全参数优化
            self.optimizer = AdamW(
                self.model.parameters(),
                lr=train_config.lr,
                weight_decay=train_config.weight_decay,
            )
            print(f"[Optimizer] 全参数优化")

        # 学习率调度器（余弦退火 + warmup）
        self.scheduler = self._create_scheduler()

        # 训练日志
        self.train_losses: list[float] = []
        self.epoch_losses: list[tuple[int, float]] = []

    def _create_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        """创建带 warmup 的余弦退火学习率调度器。"""
        total_steps = self.cfg.epochs
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                # Warmup 阶段：线性增长
                return current_step / max(warmup_steps, 1)
            else:
                # 余弦退火
                progress = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """计算 teacher forcing 损失。

        核心思想：
        - logits: model(input_ids) → (B, T, vocab_size)
        - labels: input_ids 本身
        - 将 logits 在时间维度上左移一位，labels 右移一位
        - 计算交叉熵，忽略 padding token（-1 或 pad_id）

        Args:
            logits: 模型输出的 logits (B, T, vocab_size)
            labels: 目标 token IDs (B, T)

        Returns:
            标量 loss 值
        """
        B, T, V = logits.shape

        # 左移 logits 和 labels（teacher forcing）
        # logits[:, :-1, :] → 预测下一个 token
        # labels[:, 1:]     → 目标 token
        logits_shifted = logits[:, :-1, :].contiguous().view(-1, V)  # (B*(T-1), V)
        labels_shifted = labels[:, 1:].contiguous().view(-1)          # (B*(T-1))

        # 计算交叉熵损失
        loss = F.cross_entropy(logits_shifted, labels_shifted, ignore_index=0)

        return loss

    def _clip_gradients(self) -> float:
        """梯度裁剪，返回裁剪前的梯度范数。"""
        return torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.cfg.max_grad_norm,
        ).item()

    def train_epoch(self) -> float:
        """训练一个 epoch。

        Returns:
            该 epoch 的平均 loss
        """
        self.model.train()
        dataloader = DataLoader(
            self.dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=False,
        )

        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(self.device)    # (B, T)
            labels = batch["labels"].to(self.device)           # (B, T)

            # 前向传播
            result = self.model(input_ids)
            logits = result["logits"]  # (B, T, vocab_size)

            # 计算损失
            loss = self._compute_loss(logits, labels)

            # 反向传播
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # 梯度裁剪
            grad_norm = self._clip_gradients()

            # 参数更新
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        self.train_losses.append(avg_loss)
        return avg_loss

    def train(self) -> dict[str, Any]:
        """执行完整训练流程。

        Returns:
            训练结果字典（包含 losses, metrics 等）
        """
        print(f"\n开始训练: {self.cfg.epochs} epochs, batch_size={self.cfg.batch_size}")
        print(f"学习率: {self.cfg.lr}, LoRA: {'启用' if self.cfg.apply_lora else '禁用'}\n")

        best_loss = float("inf")

        for epoch in range(1, self.cfg.epochs + 1):
            epoch_start = time.time()

            # 训练
            epoch_loss = self.train_epoch()
            current_lr = self.optimizer.param_groups[0]["lr"]

            # 记录
            elapsed = time.time() - epoch_start
            self.epoch_losses.append((epoch, epoch_loss))

            # 打印进度
            loss_improvement = best_loss - epoch_loss
            status = "✓ 新最优" if epoch_loss < best_loss else ""
            if status:
                best_loss = epoch_loss

            print(
                f"Epoch {epoch:3d}/{self.cfg.epochs} | "
                f"Loss: {epoch_loss:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {elapsed:.1f}s | "
                f"Best: {best_loss:.4f} {status}"
            )

            # 定期保存检查点
            if epoch % self.cfg.save_every_n_epochs == 0 or epoch == self.cfg.epochs:
                self.save_checkpoint(epoch, epoch_loss)

        print(f"\n训练完成！最终 Loss: {best_loss:.4f}")
        return {
            "train_losses": self.train_losses,
            "epoch_losses": self.epoch_losses,
            "best_loss": best_loss,
            "final_epoch": self.cfg.epochs,
        }

    def save_checkpoint(
        self,
        epoch: int,
        loss: float,
        filename: str = "latest.pt",
    ) -> Path:
        """保存检查点。

        Args:
            epoch: 当前 epoch
            loss: 当前 loss
            filename: 检查点文件名

        Returns:
            检查点文件路径
        """
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.checkpoints_dir / filename

        checkpoint = {
            "epoch": epoch,
            "loss": loss,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "train_losses": self.train_losses.copy(),
            "config": asdict(self.cfg),
            "model_config": {
                "d_model": self.cfg.d_model,
                "n_heads": self.cfg.n_heads,
                "n_layers": self.cfg.n_layers,
                "vocab_size": self.cfg.vocab_size,
                "lora_rank": self.cfg.lora_rank,
                "lora_alpha": self.cfg.lora_alpha,
                "apply_lora": self.cfg.apply_lora,
            },
        }

        torch.save(checkpoint, filepath)
        print(f"[Checkpoint] 已保存到: {filepath}")
        return filepath

    def load_checkpoint(self, filepath: Path) -> None:
        """加载检查点。

        Args:
            filepath: 检查点文件路径
        """
        if not filepath.exists():
            raise FileNotFoundError(f"检查点文件不存在: {filepath}")

        checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.train_losses = checkpoint.get("train_losses", [])

        # 恢复配置
        cfg_dict = checkpoint.get("config", {})
        for key, value in cfg_dict.items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, value)

        print(f"[Checkpoint] 已从 {filepath} 加载（epoch={checkpoint['epoch']}, loss={checkpoint['loss']:.4f}）")

    def generate(self, prompt_text: str, max_new_tokens: int = 50, temperature: float = 0.8, top_k: int = 20) -> str:
        """使用训练好的模型生成文本。

        Args:
            prompt_text: 输入提示文本
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度
            top_k: Top-k 采样

        Returns:
            生成的文本
        """
        self.model.eval()

        # 编码提示
        token_ids = self.tokenizer.encode(prompt_text)
        input_tensor = torch.tensor([token_ids], dtype=torch.long).to(self.device)

        # 生成
        with torch.no_grad():
            generated = self.model.generate(
                input_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )

        # 解码
        generated_ids = generated[0].tolist()
        return self.tokenizer.decode(generated_ids)


# ============================================================
# 5. 推理评估
# ============================================================
def evaluate_generation(trainer: Trainer, dataset: InstructionDataset, num_samples: int = 5) -> None:
    """在训练结束后评估生成效果。

    Args:
        trainer: 训练器实例
        dataset: 数据集
        num_samples: 评估样本数
    """
    print(f"\n{'='*60}")
    print("推理评估（生成测试）")
    print(f"{'='*60}\n")

    for i in range(min(num_samples, len(dataset))):
        sample = dataset.samples[i]
        prompt = sample.prompt

        # 生成
        generated = trainer.generate(prompt, max_new_tokens=30, temperature=0.7)

        print(f"--- 样本 {i+1} ---")
        print(f"指令: {sample.instruction}")
        if sample.input:
            print(f"输入: {sample.input}")
        print(f"期望输出: {sample.output}")
        print(f"生成输出: {generated}")
        print()


# ============================================================
# 6. 主函数
# ============================================================
def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Step 11: SFT + LoRA 微调训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 模型配置
    parser.add_argument("--d-model", type=int, default=256, help="隐藏层维度")
    parser.add_argument("--n-heads", type=int, default=8, help="注意力头数")
    parser.add_argument("--n-layers", type=int, default=4, help="Transformer 层数")
    parser.add_argument("--vocab-size", type=int, default=0,
                        help="词汇表大小；0=使用实际大小并向上取整到 8 的倍数；>0 则使用 user 值（不低于实际）")
    parser.add_argument("--max-seq-len", type=int, default=256, help="最大序列长度")
    parser.add_argument("--lora-rank", type=int, default=4, help="LoRA 秩")
    parser.add_argument("--lora-alpha", type=float, default=8.0, help="LoRA alpha")
    parser.add_argument("--no-lora", action="store_true", help="禁用 LoRA（全参数微调）")

    # 训练配置
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=4, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="梯度裁剪最大值")

    # 数据配置
    parser.add_argument("--dataset", type=str, default=str(DATASET_PATH), help="数据集路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    # 输出配置
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="检查点目录")
    parser.add_argument("--resume", type=str, default=None, help="从检查点恢复训练")

    # 其他
    parser.add_argument("--eval-after-train", action="store_true", help="训练后进行推理评估")
    parser.add_argument("--device", type=str, default="auto",
                        help="训练设备：auto(优先 cuda)/cuda/cpu")

    return parser.parse_args()


def main() -> None:
    """主入口函数。"""
    args = parse_args()

    # 确定数据集路径
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"[错误] 数据集不存在: {dataset_path}")
        print("[提示] 请确保 step11/data/alpaca_style.jsonl 存在")
        sys.exit(1)

    # 创建训练配置
    train_cfg = TrainConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        apply_lora=not args.no_lora,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
    )

    # 解析 device（auto → cuda if available else cpu）
    if train_cfg.device == "auto":
        chosen_device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Device] auto 选择: {chosen_device}")
        train_cfg = TrainConfig(**{**asdict(train_cfg), "device": chosen_device})

    # 训练 tokenizer（使用数据集中的所有文本）
    print("[1/4] 训练 Tokenizer...")
    tokenizer = SimpleTokenizer()

    # 读取所有文本用于训练 tokenizer
    texts: list[str] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                instruction = data.get("instruction", "")
                inp = data.get("input", "")
                output = data.get("output", "")
                if instruction:
                    texts.append(instruction)
                if inp:
                    texts.append(inp)
                if output:
                    texts.append(output)
            except json.JSONDecodeError:
                continue

    tokenizer.train_char_level(texts)

    # 确定最终 vocab_size
    actual_vocab_size = tokenizer.vocab_size_actual()
    if args.vocab_size == 0:
        # 默认：使用实际大小，向上取整到 8 的倍数
        train_cfg.vocab_size = ((actual_vocab_size + 7) // 8) * 8
        print(f"[Tokenizer] 实际词汇表大小: {actual_vocab_size} → 对齐到 {train_cfg.vocab_size}")
    else:
        rounded_user = ((args.vocab_size + 7) // 8) * 8
        if args.vocab_size < actual_vocab_size:
            print(f"[警告] 用户指定 vocab_size={args.vocab_size} < 实际大小 {actual_vocab_size}，"
                  f"已自动提升到 {rounded_user}")
        train_cfg.vocab_size = max(rounded_user, actual_vocab_size)
        print(f"[Tokenizer] 实际词汇表大小: {actual_vocab_size}，使用 vocab_size={train_cfg.vocab_size}")

    # 创建数据集
    print(f"\n[2/4] 加载数据集...")
    dataset = InstructionDataset(dataset_path, tokenizer, max_seq_len=train_cfg.max_seq_len)

    if len(dataset) == 0:
        print("[错误] 数据集中没有有效样本")
        sys.exit(1)

    # 创建训练器
    print(f"\n[3/4] 初始化模型和训练器...")
    trainer = Trainer(train_cfg, dataset, tokenizer)

    # 加载检查点（如果需要恢复）
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            trainer.load_checkpoint(resume_path)

    # 训练
    print(f"\n[4/4] 开始训练...")
    results = trainer.train()

    # 训练后评估
    if args.eval_after_train:
        evaluate_generation(trainer, dataset, num_samples=5)

    # 保存最终结果
    results_path = Path(train_cfg.checkpoint_dir) / "training_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    # 序列化结果
    serializable_results: dict[str, Any] = {
        "train_losses": results["train_losses"],
        "epoch_losses": [list(item) for item in results["epoch_losses"]],
        "best_loss": results["best_loss"],
        "final_epoch": results["final_epoch"],
        "config": asdict(train_cfg),
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)

    print(f"\n[保存] 训练结果已保存到: {results_path}")
    print(f"训练完成！")


if __name__ == "__main__":
    main()
