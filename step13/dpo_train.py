#!/usr/bin/env python3
"""
Step 13：DPO（Direct Preference Optimization）训练脚本
=====================================================
DPO 损失（Rafael et al., 2023）：
    L_DPO = -log_sigmoid( beta * ( (log pi_w(y_w|x) - log pi_ref(y_w|x))
                                  - (log pi_w(y_l|x) - log pi_ref(y_l|x)) ) )

其中：
  - pi_w  = policy model（可训练，来自 SFT checkpoint）
  - pi_ref = reference model（冻结，初始化为 pi_w 的副本）
  - beta   = 温度超参数（控制与 SFT 目标的偏离程度）
  - y_w/y_l = chosen/rejected response

本实现仅对 completion tokens 计算 log-prob（prompt tokens 被 mask 掉）。

用法：
    python dpo_train.py --epochs 1 --max-steps 50 --device cpu
    python dpo_train.py --sft-checkpoint ../step11/checkpoints/latest.pt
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

from _step11 import (
    DecoderOnlyLM,
    DecoderOnlyLMConfig,
    SimpleTokenizer,
    InstructionSample,
)


# ── 路径常量 ──────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent.resolve()
PREF_DATA      = PROJECT_ROOT / "data" / "preferences.jsonl"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results"


# ── DPO Dataset ───────────────────────────────────────────────────
@dataclass
class DPOSample:
    prompt_ids:   list[int]
    chosen_ids:   list[int]
    rejected_ids: list[int]
    # 在完整序列中，prompt 部分的 token 数（用于 mask）
    prompt_len: int


class DPODataset(Dataset):
    def __init__(
        self,
        data_path: Path,
        tokenizer: SimpleTokenizer,
        max_seq_len: int = 128,
        max_samples: int | None = None,
    ) -> None:
        self.samples: list[DPOSample] = []
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    prompt_text = rec["prompt"]
                    chosen_text = rec["chosen"]
                    rejected_text = rec["rejected"]

                    p_ids = tokenizer.encode(prompt_text)
                    c_ids = tokenizer.encode(f"{prompt_text}{chosen_text}")
                    r_ids = tokenizer.encode(f"{prompt_text}{rejected_text}")

                    # 记录 prompt 长度（用于后续 mask）
                    prompt_len = len(p_ids)

                    # 截断
                    p_ids  = p_ids[:max_seq_len]
                    c_ids  = c_ids[:max_seq_len]
                    r_ids  = r_ids[:max_seq_len]

                    self.samples.append(DPOSample(p_ids, c_ids, r_ids, prompt_len))

                    if max_samples and len(self.samples) >= max_samples:
                        break
                except (json.JSONDecodeError, KeyError):
                    continue

        print(f"[DPO Dataset] 加载了 {len(self.samples)} 条样本")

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
            "prompt_ids":   pad_seq(sample.prompt_ids),
            "chosen_ids":   pad_seq(sample.chosen_ids),
            "rejected_ids": pad_seq(sample.rejected_ids),
            "prompt_len":   torch.tensor(sample.prompt_len, dtype=torch.long),
        }


# ── 训练配置 ──────────────────────────────────────────────────────
@dataclass
class DPOConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    vocab_size: int = 5025
    max_seq_len: int = 128
    beta: float = 0.1
    epochs: int = 1
    max_steps: int = 500
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.01
    seed: int = 42
    device: str = "cpu"
    sft_checkpoint: str | None = None
    out_dir: str = "checkpoints"
    max_samples: int | None = None


# ── 工具函数 ──────────────────────────────────────────────────────
def _masked_logprobs(
    model: DecoderOnlyLM,
    input_ids: torch.Tensor,
    prompt_len_tensor: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """
    计算模型在 input_ids 上的 token log-probabilities，
    但仅保留 prompt 之后的 token（completion tokens）。

    Args:
        model: DecoderOnlyLM（训练模式）
        input_ids: (B, T)
        prompt_len_tensor: (B,) 每个样本的 prompt token 数
        pad_id: padding token ID

    Returns:
        completion_logprobs: (B,)  sum of log P(token_t | previous) for t > prompt_len
    """
    B, T = input_ids.shape
    # prompt_len 可能来自 DataLoader 的 (B,1)；统一展平，避免广播成 (B,T)
    prompt_len_tensor = prompt_len_tensor.reshape(-1)
    result = model(input_ids)
    logits = result["logits"]  # (B, T, vocab_size)

    # log softmax：必须用 log 概率，不能用原始 logits
    log_probs = F.log_softmax(logits, dim=-1)  # (B, T, V)

    # 模型在位置 t 预测 token t+1：logits[:, :-1] 对齐 input_ids[:, 1:]
    shifted_log_probs = log_probs[:, :-1, :]        # (B, T-1, V)
    shifted_targets = input_ids[:, 1:]              # (B, T-1)

    target_logprobs = shifted_log_probs.gather(
        2, shifted_targets.unsqueeze(-1)
    ).squeeze(-1)  # (B, T-1)

    # completion 从 prompt 的最后一个 token 开始预测：
    # completion token 下标为 P..T-1，对应 shifted 位置 P-1..T-2
    arange = torch.arange(T - 1, device=input_ids.device).unsqueeze(0)
    prompt_len_exp = prompt_len_tensor.unsqueeze(1)
    mask = (arange >= (prompt_len_exp - 1)).float()

    # 排除 padding token 的贡献
    target_not_pad = (shifted_targets != pad_id).float()

    effective_mask = mask * target_not_pad
    num_effective = effective_mask.sum(dim=1).clamp(min=1)
    # 长度归一化：不同 chosen/rejected 长度差异很大，直接用 sum 会让
    # 「更短的序列 log-prob 更接近 0」成为捷径，导致长度偏置与训练不稳定。
    # 这里用 per-token 平均 log-prob（length-normalized DPO）。
    completion_logprobs = (
        (target_logprobs * effective_mask).sum(dim=1) / num_effective
    )

    return completion_logprobs


# ── DPO 训练器 ────────────────────────────────────────────────────
class DPOTrainer:
    def __init__(self, cfg: DPOConfig, dataset: DPODataset) -> None:
        self.cfg = cfg
        self.dataset = dataset
        self.device = torch.device(cfg.device)

        out_dir = Path(cfg.out_dir)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
        self.out_dir = out_dir
        self.checkpoints_dir = out_dir / "checkpoints"
        self.results_dir = out_dir / "results"

        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        pad_id = dataset.tokenizer.vocab.get("<pad>", 0)
        self.pad_id = pad_id

        # ── 创建 Policy Model ──────────────────────────────────────
        if cfg.sft_checkpoint and Path(cfg.sft_checkpoint).exists():
            ckpt = torch.load(cfg.sft_checkpoint, map_location="cpu", weights_only=True)
            mcfg_dict = ckpt.get("model_config", {})
            full_cfg = ckpt.get("config", {})
            mcfg = DecoderOnlyLMConfig(
                d_model=mcfg_dict.get("d_model", cfg.d_model),
                n_heads=mcfg_dict.get("n_heads", cfg.n_heads),
                n_layers=mcfg_dict.get("n_layers", cfg.n_layers),
                vocab_size=mcfg_dict.get("vocab_size", cfg.vocab_size),
                max_seq_len=full_cfg.get("max_seq_len", cfg.max_seq_len),
                apply_lora=mcfg_dict.get("apply_lora", False),
                lora_rank=mcfg_dict.get("lora_rank", 4),
                lora_alpha=mcfg_dict.get("lora_alpha", 8.0),
            )
            self.policy_model = DecoderOnlyLM(mcfg).to(self.device)
            self.policy_model.load_state_dict(ckpt["model_state_dict"])
            print(f"[DPO] 从 SFT checkpoint 加载 policy model: {cfg.sft_checkpoint}")
        else:
            mcfg = DecoderOnlyLMConfig(
                d_model=cfg.d_model, n_heads=cfg.n_heads, n_layers=cfg.n_layers,
                vocab_size=cfg.vocab_size, max_seq_len=cfg.max_seq_len,
            )
            self.policy_model = DecoderOnlyLM(mcfg).to(self.device)
            print("[DPO] 从头开始训练（无 SFT checkpoint）")

        # ── Reference Model（冻结， deepcopy）──────────────────────
        ref_mcfg = DecoderOnlyLMConfig(
            d_model=mcfg.d_model, n_heads=mcfg.n_heads, n_layers=mcfg.n_layers,
            vocab_size=mcfg.vocab_size, max_seq_len=mcfg.max_seq_len,
            apply_lora=mcfg.apply_lora, lora_rank=mcfg.lora_rank,
            lora_alpha=mcfg.lora_alpha,
        )
        self.ref_model = DecoderOnlyLM(ref_mcfg).to(self.device)
        self.ref_model.load_state_dict(self.policy_model.state_dict())
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        self.ref_model.eval()

        total_params = sum(p.numel() for p in self.policy_model.parameters())
        print(f"  Policy 总参数量: {total_params:,}")

        # ── 优化器（仅 policy）─────────────────────────────────────
        self.optimizer = AdamW(
            self.policy_model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        total_steps = min(cfg.max_steps, cfg.epochs * max(1, len(dataset) // cfg.batch_size))
        warmup_steps = int(total_steps * 0.1)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.train_losses: list[float] = []
        self.epoch_metrics: list[dict] = []

    def _dpo_loss(
        self,
        logp_w: torch.Tensor,
        logp_l: torch.Tensor,
        ref_logp_w: torch.Tensor,
        ref_logp_l: torch.Tensor,
    ) -> torch.Tensor:
        """
        DPO 损失：
          L = -log_sigmoid( beta * ( (logp_w - ref_logp_w) - (logp_l - ref_logp_l) ) )
        """
        diff = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)
        return -F.logsigmoid(self.cfg.beta * diff).mean()

    def train_step(self, batch: dict[str, torch.Tensor]) -> tuple[float, float, float, float]:
        """执行一步 DPO 训练，返回 (loss, margin, chosen_logp, rejected_logp)。"""
        self.policy_model.train()
        self.ref_model.eval()

        chosen_ids   = batch["chosen_ids"].to(self.device)     # (B, T)
        rejected_ids = batch["rejected_ids"].to(self.device)    # (B, T)
        prompt_len   = batch["prompt_len"].to(self.device)      # (B,)

        with torch.no_grad():
            ref_chosen_logp  = _masked_logprobs(self.ref_model, chosen_ids,   prompt_len, self.pad_id)
            ref_rejected_logp = _masked_logprobs(self.ref_model, rejected_ids, prompt_len, self.pad_id)

        pi_chosen_logp  = _masked_logprobs(self.policy_model, chosen_ids,   prompt_len, self.pad_id)
        pi_rejected_logp = _masked_logprobs(self.policy_model, rejected_ids, prompt_len, self.pad_id)

        loss = self._dpo_loss(pi_chosen_logp, pi_rejected_logp, ref_chosen_logp, ref_rejected_logp)

        # 反向传播
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()

        margin = (pi_chosen_logp - pi_rejected_logp).mean().item()
        return (
            loss.item(),
            margin,
            pi_chosen_logp.mean().item(),
            pi_rejected_logp.mean().item(),
        )

    def train(self) -> dict[str, Any]:
        """执行 DPO 训练。"""
        print(f"[DPO 训练] beta={self.cfg.beta}, epochs={self.cfg.epochs}, "
              f"max_steps={self.cfg.max_steps}, batch_size={self.cfg.batch_size}")

        dataloader = DataLoader(
            self.dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=0,
        )

        total_loss = 0.0
        total_margin = 0.0
        step_count = 0
        max_steps = self.cfg.max_steps

        for epoch in range(1, self.cfg.epochs + 1):
            epoch_start = time.time()
            epoch_loss = 0.0
            epoch_margin = 0.0
            n_batches = 0

            for batch in dataloader:
                if max_steps and step_count >= max_steps:
                    break

                loss, margin, ch_logp, rej_logp = self.train_step(batch)
                epoch_loss += loss
                epoch_margin += margin
                n_batches += 1
                step_count += 1

                if step_count % 10 == 0 or step_count == 1:
                    print(
                        f"  Step {step_count} | Loss: {loss:.4f} | "
                        f"Margin: {margin:.4f} | "
                        f"LogP(chosen): {ch_logp:.4f} | LogP(rejected): {rej_logp:.4f}"
                    )

            if n_batches > 0:
                avg_loss = epoch_loss / n_batches
                avg_margin = epoch_margin / n_batches
                self.train_losses.append(avg_loss)
                elapsed = time.time() - epoch_start
                self.epoch_metrics.append({
                    "epoch": epoch, "loss": avg_loss, "margin": avg_margin,
                    "steps": n_batches, "time": elapsed,
                })
                print(
                    f"Epoch {epoch}/{self.cfg.epochs} | "
                    f"Loss: {avg_loss:.4f} | Margin: {avg_margin:.4f} | "
                    f"Steps: {n_batches} | Time: {elapsed:.1f}s"
                )

            if max_steps and step_count >= max_steps:
                break

        print(f"\n[DPO 训练完成] 共 {step_count} steps，最终 Loss: {self.train_losses[-1]:.4f}" if self.train_losses else "")
        return {
            "train_losses": self.train_losses,
            "epoch_metrics": self.epoch_metrics,
            "total_steps": step_count,
        }

    def save_checkpoint(self, step: int) -> Path:
        filepath = self.checkpoints_dir / "dpo.pt"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "step": step,
            "model_state_dict": self.policy_model.state_dict(),
            "config": {**asdict(self.cfg), "apply_lora": self.policy_model.config.apply_lora,
                       "max_seq_len": self.policy_model.config.max_seq_len,
                       "lora_rank": self.policy_model.config.lora_rank,
                       "lora_alpha": self.policy_model.config.lora_alpha},
        }, filepath)
        print(f"[Checkpoint] 已保存到: {filepath}")
        return filepath


# ── 主函数 ────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 13: DPO 训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta 参数")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--sft-checkpoint", type=str, default=None,
                        help="step11 SFT checkpoint 路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--data", type=str, default=str(PREF_DATA))
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[错误] 偏好数据不存在: {data_path}")
        print("[提示] 请先运行: python make_preference_data.py")
        sys.exit(1)

    # 加载 tokenizer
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

    # 确定 vocab_size
    sft_vocab = 5025
    if args.sft_checkpoint and Path(args.sft_checkpoint).exists():
        ckpt = torch.load(args.sft_checkpoint, map_location="cpu", weights_only=True)
        sft_vocab = ckpt.get("model_config", {}).get("vocab_size", 5025)
    final_vocab = max(sft_vocab, ((actual_vocab + 7) // 8) * 8)

    # 数据集
    dataset = DPODataset(
        data_path, tokenizer,
        max_seq_len=256,
        max_samples=args.max_samples,
    )

    # 配置
    cfg = DPOConfig(
        d_model=256, n_heads=8, n_layers=4, vocab_size=final_vocab,
        max_seq_len=256,
        beta=args.beta, epochs=args.epochs, max_steps=args.max_steps,
        batch_size=args.batch_size, lr=args.lr,
        seed=args.seed, device=args.device,
        sft_checkpoint=args.sft_checkpoint,
        out_dir=args.out,
        max_samples=args.max_samples,
    )

    trainer = DPOTrainer(cfg, dataset)
    results = trainer.train()
    trainer.save_checkpoint(results["total_steps"])

    # 保存结果 JSON
    trainer.results_dir.mkdir(parents=True, exist_ok=True)
    results_path = trainer.results_dir / "dpo.json"
    serializable = {
        "train_losses": results["train_losses"],
        "epoch_metrics": results["epoch_metrics"],
        "total_steps": results["total_steps"],
        "config": asdict(cfg),
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"[保存] 结果已保存到: {results_path}")


if __name__ == "__main__":
    main()
