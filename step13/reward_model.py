#!/usr/bin/env python3
"""
Step 13：Reward Model（奖励模型）
==================================
RewardModel 封装 DecoderOnlyLM，在最后一层隐藏状态上附加一个标量投影头
（Linear(d_model, 1)），用于衡量给定输入序列的"质量"。

前向传播时，使用最后一个非 padding token 的隐藏状态投影得到标量 reward。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

# 从 step11 导入基础模型（按文件路径加载，避免与 step12/model.py 冲突）
from _step11 import DecoderOnlyLM, DecoderOnlyLMConfig


class RewardModel(nn.Module):
    """在 DecoderOnlyLM 基础上叠加标量奖励头的模型。

    架构：
        input_ids → DecoderOnlyLM → 最后非 pad 位置的 hidden state
                  → Linear(d_model, 1) → scalar reward (B,)

    Args:
        base_model: DecoderOnlyLM 实例（通常与 SFT 模型共享权重）
    """

    def __init__(self, base_model: DecoderOnlyLM) -> None:
        super().__init__()
        self.backbone = base_model
        config = base_model.config
        self.reward_head = nn.Linear(config.d_model, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播，返回每个样本的标量 reward。

        Args:
            input_ids: (B, T) token IDs
            attention_mask: (B, T) 可选，1 表示有效 token，0 表示 padding

        Returns:
            rewards: (B,) 标量奖励
        """
        # 使用 backbone 获取隐藏状态（不计算 loss）
        result = self.backbone(input_ids)
        hidden = result["logits"]  # 这里拿不到 hidden，需要复用 embed+blocks+norm
        # ── 重新计算 hidden states ──────────────────────────────────────
        B, T = input_ids.shape
        x = self.backbone.embed(input_ids)
        x = self.backbone.dropout(x)
        for block in self.backbone.blocks:
            x = block(x)
        x = self.backbone.norm(x)  # (B, T, d_model)

        # 找到每个样本最后一个非 padding token 的位置
        if attention_mask is None:
            # 默认：用 <eos> (通常非0) 或最后一个 token
            # 保守做法：取最后一个位置（训练时序列已经 padded）
            last_pos = T - 1
        else:
            # attention_mask: 1=valid, 0=pad
            mask_expanded = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
            positions = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1, T)
            last_pos = (mask_expanded.squeeze(-1).sum(dim=1) - 1).long().clamp(min=0)

        # 提取最后一个有效 token 的 hidden state
        # gather: batch_index = arange(B), seq_index = last_pos
        batch_idx = torch.arange(B, device=input_ids.device)
        last_hidden = x[batch_idx, last_pos, :]  # (B, d_model)

        # 投影到标量
        reward = self.reward_head(last_hidden).squeeze(-1)  # (B,)
        return reward

    def save(self, filepath: Path) -> None:
        """保存检查点（参数 + buffer 分开存储）。"""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.backbone.config
        all_state = self.state_dict()
        # 分离参数和 buffer（buffer key 不含 .weight/.bias）
        param_state = {k: v for k, v in all_state.items()
                       if k.endswith(".weight") or k.endswith(".bias")}
        buffer_state = {k: v for k, v in all_state.items()
                        if not (k.endswith(".weight") or k.endswith(".bias"))}
        torch.save({
            "model_state_dict": param_state,
            "model_buffers": buffer_state,
            "config": {
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "n_layers": cfg.n_layers,
                "vocab_size": cfg.vocab_size,
                "max_seq_len": cfg.max_seq_len,
                "apply_lora": cfg.apply_lora,
                "lora_rank": cfg.lora_rank,
                "lora_alpha": cfg.lora_alpha,
            },
        }, filepath)

    @classmethod
    def load(cls, filepath: Path, device: str = "cpu") -> "RewardModel":
        """加载检查点。自动推断 max_seq_len（兼容旧格式）。"""
        ckpt = torch.load(filepath, map_location=device, weights_only=False)
        cfg_dict = ckpt["config"]
        # 从 buffer 形状推断 max_seq_len（兼容旧格式中 config 与 buffer 不一致的情况）
        inferred_max_seq = None
        if "model_buffers" in ckpt:
            for v in ckpt["model_buffers"].values():
                if v.dim() == 4 and v.shape[0] == 1 and v.shape[1] == 1:
                    inferred_max_seq = v.shape[2]
                    break
        max_seq_len = cfg_dict.get("max_seq_len", inferred_max_seq or 512)
        config = DecoderOnlyLMConfig(
            d_model=cfg_dict["d_model"],
            n_heads=cfg_dict["n_heads"],
            n_layers=cfg_dict["n_layers"],
            vocab_size=cfg_dict["vocab_size"],
            max_seq_len=max_seq_len,
            apply_lora=cfg_dict.get("apply_lora", False),
            lora_rank=cfg_dict.get("lora_rank", 4),
            lora_alpha=cfg_dict.get("lora_alpha", 8.0),
        )
        rm = cls(DecoderOnlyLM(config))
        # 只加载参数（不含 buffer），buffer 由 config 重建后手动覆盖
        param_sd = {k: v for k, v in ckpt["model_state_dict"].items()
                    if not any(k.startswith(f"backbone.blocks.{i}.attn.rope_") for i in range(10))}
        rm.load_state_dict(param_sd, strict=False)
        # 恢复 buffer
        if "model_buffers" in ckpt:
            for k, v in ckpt["model_buffers"].items():
                parts = k.split(".")
                obj = rm
                for part in parts[:-1]:
                    if part.isdigit():
                        obj = obj[int(part)]
                    else:
                        obj = getattr(obj, part)
                obj._buffers[parts[-1]] = v
        rm.to(device)
        return rm


def create_reward_model(
    sft_checkpoint: Optional[Path] = None,
    device: str = "cpu",
    **model_kwargs,
) -> RewardModel:
    """创建 RewardModel，支持从 SFT 检查点初始化。

    Args:
        sft_checkpoint: 可选的 step11 SFT 检查点路径
        device: 设备
        **model_kwargs: 传递给 DecoderOnlyLMConfig 的额外参数

    Returns:
        RewardModel 实例
    """
    if sft_checkpoint is not None and sft_checkpoint.exists():
        ckpt = torch.load(sft_checkpoint, map_location=device, weights_only=True)
        # 尝试从 checkpoint 恢复配置
        model_cfg_dict = ckpt.get("model_config", {})
        cfg = DecoderOnlyLMConfig(
            d_model=model_cfg_dict.get("d_model", 256),
            n_heads=model_cfg_dict.get("n_heads", 8),
            n_layers=model_cfg_dict.get("n_layers", 4),
            vocab_size=model_cfg_dict.get("vocab_size", 5025),
            **model_kwargs,
        )
        backbone = DecoderOnlyLM(cfg).to(device)
        backbone.load_state_dict(ckpt["model_state_dict"])
        backbone.eval()
    else:
        cfg = DecoderOnlyLMConfig(**model_kwargs)
        backbone = DecoderOnlyLM(cfg).to(device)

    rm = RewardModel(backbone).to(device)
    return rm


if __name__ == "__main__":
    # 快速自检
    device = "cpu"
    cfg = DecoderOnlyLMConfig(d_model=64, n_heads=4, n_layers=1, vocab_size=100)
    rm = RewardModel(DecoderOnlyLM(cfg)).to(device)

    B, T = 2, 8
    input_ids = torch.randint(1, 99, (B, T))
    mask = torch.ones(B, T, dtype=torch.long)
    mask[0, -2:] = 0  # 第一个样本最后两位 pad

    rewards = rm(input_ids, mask)
    print(f"input_ids shape: {input_ids.shape}")
    print(f"rewards shape: {rewards.shape}")
    print(f"rewards: {rewards.tolist()}")
    assert rewards.shape == (B,), f"Expected (B,), got {rewards.shape}"
    print("[OK] RewardModel sanity check passed.")
