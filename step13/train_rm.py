#!/usr/bin/env python3
"""
Step 13：Reward Model 训练脚本（ Bradley-Terry Loss ）
======================================================
对偏好数据训练 RewardModel，损失为：
    L = -log_sigmoid(r_chosen - r_rejected)
同时跟踪 accuracy（chosen reward > rejected reward 的比例）。

用法：
    python train_rm.py --epochs 3 --device cpu --max-samples 400
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

try:
    from reward_model import RewardModel
    from make_preference_data import InstructionSample
    from _step11 import DecoderOnlyLM, DecoderOnlyLMConfig
except ImportError:
    # 运行目录不在 step13 时（如从外部 import），补充路径
    sys.path.insert(0, str(Path(__file__).parent.parent / "step11"))
    sys.path.insert(0, str(Path(__file__).parent))
    from model import DecoderOnlyLM, DecoderOnlyLMConfig  # noqa: F401
    from reward_model import RewardModel  # noqa: F401
    from make_preference_data import InstructionSample  # noqa: F401


# ── 路径常量 ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()
PREF_DATA    = PROJECT_ROOT / "data" / "preferences.jsonl"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR   = PROJECT_ROOT / "results"


# ── Tokenizer（复用 step11）────────────────────────────────────────
try:
    from sft_lora import SimpleTokenizer, TrainConfig
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent / "step11"))
    from sft_lora import SimpleTokenizer, TrainConfig  # noqa: F401


# ── Preference Dataset ────────────────────────────────────────────
@dataclass
class PreferenceSample:
    prompt_ids: list[int]
    chosen_ids: list[int]
    rejected_ids: list[int]


class PreferenceDataset(Dataset):
    """偏好数据集：每条样本包含 prompt + chosen response + rejected response。"""

    def __init__(
        self,
        data_path: Path,
        tokenizer: SimpleTokenizer,
        max_seq_len: int = 128,
        max_samples: int | None = None,
    ) -> None:
        self.samples: list[PreferenceSample] = []
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    prompt = rec["prompt"]
                    chosen = rec["chosen"]
                    rejected = rec["rejected"]

                    # 构造完整序列：prompt + response
                    full_chosen  = f"{prompt}{chosen}"
                    full_rejected = f"{prompt}{rejected}"

                    p_ids  = tokenizer.encode(prompt)
                    c_ids  = tokenizer.encode(full_chosen)
                    r_ids  = tokenizer.encode(full_rejected)

                    # 截断到 max_seq_len
                    p_ids  = p_ids[:max_seq_len]
                    c_ids  = c_ids[:max_seq_len]
                    r_ids  = r_ids[:max_seq_len]

                    self.samples.append(PreferenceSample(p_ids, c_ids, r_ids))

                    if max_samples and len(self.samples) >= max_samples:
                        break
                except (json.JSONDecodeError, KeyError):
                    continue

        print(f"[Dataset] 加载了 {len(self.samples)} 条偏好样本")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        pad_id = self.tokenizer.vocab.get("<pad>", 0)

        def pad_seq(seq: list[int]) -> torch.Tensor:
            if len(seq) < self.max_seq_len:
                seq = seq + [pad_id] * (self.max_seq_len - len(seq))
            return torch.tensor(seq[:self.max_seq_len], dtype=torch.long)

        return {
            "prompt_ids":  pad_seq(sample.prompt_ids),
            "chosen_ids":  pad_seq(sample.chosen_ids),
            "rejected_ids": pad_seq(sample.rejected_ids),
        }


# ── 训练配置 ──────────────────────────────────────────────────────
@dataclass
class RMTrainConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    vocab_size: int = 5025
    max_seq_len: int = 128
    epochs: int = 3
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    seed: int = 42
    device: str = "cpu"
    max_samples: int | None = None
    checkpoint_dir: str = "checkpoints"
    sft_checkpoint: str | None = None  # 可选：从 SFT 检查点初始化


# ── 训练器 ────────────────────────────────────────────────────────
class RMTrainer:
    def __init__(
        self,
        cfg: RMTrainConfig,
        dataset: PreferenceDataset,
    ) -> None:
        self.cfg = cfg
        self.dataset = dataset
        self.device = torch.device(cfg.device)

        ckpt_dir = Path(cfg.checkpoint_dir)
        if not ckpt_dir.is_absolute():
            ckpt_dir = PROJECT_ROOT / ckpt_dir
        self.checkpoints_dir = ckpt_dir

        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        # 创建 RewardModel
        sft_ckpt = Path(cfg.sft_checkpoint) if cfg.sft_checkpoint else None
        if sft_ckpt and sft_ckpt.exists():
            ckpt = torch.load(sft_ckpt, map_location="cpu", weights_only=True)
            mcfg_dict = ckpt.get("model_config", {})
            mcfg = DecoderOnlyLMConfig(
                d_model=mcfg_dict.get("d_model", cfg.d_model),
                n_heads=mcfg_dict.get("n_heads", cfg.n_heads),
                n_layers=mcfg_dict.get("n_layers", cfg.n_layers),
                vocab_size=mcfg_dict.get("vocab_size", cfg.vocab_size),
            )
            backbone = DecoderOnlyLM(mcfg)
            backbone.load_state_dict(ckpt["model_state_dict"])
            backbone.eval()
            # 解冻所有参数用于 RM 微调
            for p in backbone.parameters():
                p.requires_grad_(True)
        else:
            mcfg = DecoderOnlyLMConfig(
                d_model=cfg.d_model, n_heads=cfg.n_heads, n_layers=cfg.n_layers,
                vocab_size=cfg.vocab_size,
            )
            backbone = DecoderOnlyLM(mcfg)

        self.model = RewardModel(backbone).to(self.device)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n{'='*60}")
        print(f"RewardModel 配置:")
        print(f"  d_model={mcfg.d_model}, n_heads={mcfg.n_heads}, n_layers={mcfg.n_layers}")
        print(f"  总参数量: {total_params:,}")
        print(f"{'='*60}\n")

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        # 学习率调度器
        total_steps = cfg.epochs * max(1, len(dataset) // cfg.batch_size)
        warmup_steps = int(total_steps * cfg.warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.train_losses: list[float] = []
        self.epoch_metrics: list[dict] = []

    def _bt_loss(self, r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
        """Bradley-Terry 损失：-log sigmoid(r_chosen - r_rejected)。"""
        diff = r_chosen - r_rejected
        return -F.logsigmoid(diff).mean()

    def train_epoch(self) -> tuple[float, float]:
        """训练一个 epoch，返回 (avg_loss, avg_accuracy)。"""
        self.model.train()
        dataloader = DataLoader(
            self.dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=0,
        )

        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for batch in dataloader:
            chosen_ids  = batch["chosen_ids"].to(self.device)
            rejected_ids = batch["rejected_ids"].to(self.device)

            # 构建 attention_mask（排除 padding）
            pad_id = self.dataset.tokenizer.vocab.get("<pad>", 0)

            def make_mask(ids: torch.Tensor) -> torch.Tensor:
                return (ids != pad_id).long()

            chosen_mask  = make_mask(chosen_ids)
            rejected_mask = make_mask(rejected_ids)

            # 前向传播
            r_chosen  = self.model(chosen_ids,  chosen_mask)
            r_rejected = self.model(rejected_ids, rejected_mask)

            # 损失 + 准确率
            loss = self._bt_loss(r_chosen, r_rejected)
            acc  = (r_chosen > r_rejected).float().mean().item()

            # 反向传播
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        avg_acc  = total_acc  / max(num_batches, 1)
        self.train_losses.append(avg_loss)
        return avg_loss, avg_acc

    def train(self) -> dict[str, Any]:
        """执行完整训练。"""
        print(f"[训练] epochs={self.cfg.epochs}, batch_size={self.cfg.batch_size}, device={self.cfg.device}")

        best_acc = 0.0
        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()
            loss, acc = self.train_epoch()
            elapsed = time.time() - t0
            lr = self.scheduler.get_last_lr()[0]
            self.epoch_metrics.append({"epoch": epoch, "loss": loss, "accuracy": acc})
            status = "✓ 新最优" if acc > best_acc else ""
            if acc > best_acc:
                best_acc = acc
            print(
                f"Epoch {epoch:3d}/{self.cfg.epochs} | "
                f"Loss: {loss:.4f} | Acc: {acc:.3f} | "
                f"LR: {lr:.6f} | Time: {elapsed:.1f}s {status}"
            )

        print(f"\n训练完成！最佳 Val Accuracy: {best_acc:.3f}")
        return {
            "train_losses": self.train_losses,
            "epoch_metrics": self.epoch_metrics,
            "best_accuracy": best_acc,
        }

    def save_checkpoint(self, epoch: int, acc: float) -> Path:
        filepath = self.checkpoints_dir / "rm.pt"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch": epoch,
            "accuracy": acc,
            "model_state_dict": self.model.state_dict(),
            "config": asdict(self.cfg),
        }, filepath)
        print(f"[Checkpoint] 已保存到: {filepath}")
        return filepath


# ── 主函数 ────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 13: Reward Model 训练（Bradley-Terry）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=str, default=str(PREF_DATA))
    parser.add_argument("--sft-checkpoint", type=str, default=None,
                        help="step11 SFT 检查点路径（可选）")
    parser.add_argument("--checkpoint-dir", type=str, default=str(CHECKPOINTS_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[错误] 偏好数据不存在: {data_path}")
        print("[提示] 请先运行: python make_preference_data.py")
        sys.exit(1)

    # 加载 tokenizer（复用 step11 训练的词汇表）
    step11_ckpt = Path(__file__).parent.parent / "step11" / "checkpoints" / "latest.pt"
    if step11_ckpt.exists():
        ckpt = torch.load(step11_ckpt, map_location="cpu", weights_only=True)
        vocab_size = ckpt.get("model_config", {}).get("vocab_size", 5025)
    else:
        vocab_size = 5025

    # 训练 tokenizer
    tokenizer = SimpleTokenizer()
    texts: list[str] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                texts.append(rec.get("prompt", ""))
                texts.append(rec.get("chosen", ""))
                texts.append(rec.get("rejected", ""))
            except json.JSONDecodeError:
                continue
    tokenizer.train_char_level(texts)
    actual_vocab = tokenizer.vocab_size_actual()
    final_vocab = max(vocab_size, ((actual_vocab + 7) // 8) * 8)

    # 数据集
    dataset = PreferenceDataset(
        data_path, tokenizer,
        max_seq_len=128,
        max_samples=args.max_samples,
    )

    # 训练
    cfg = RMTrainConfig(
        d_model=256, n_heads=8, n_layers=4, vocab_size=final_vocab,
        max_seq_len=128,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        seed=args.seed, device=args.device,
        max_samples=args.max_samples,
        checkpoint_dir=args.checkpoint_dir,
        sft_checkpoint=args.sft_checkpoint,
    )
    trainer = RMTrainer(cfg, dataset)
    results = trainer.train()

    # 保存最后检查点
    trainer.save_checkpoint(cfg.epochs, results["best_accuracy"])

    # 保存结果
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / "rm.json"
    serializable = {
        "train_losses": results["train_losses"],
        "epoch_metrics": results["epoch_metrics"],
        "best_accuracy": results["best_accuracy"],
        "config": asdict(cfg),
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] 结果已保存到: {results_path}")


if __name__ == "__main__":
    main()
