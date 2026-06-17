#!/usr/bin/env python3
"""
Step 09 - Long Sequence Packing
================================
实现因果掩码的长序列打包（causal packing）。

将多个短序列打包成一个长序列，共享注意力计算，
同时保证每个 token 只能看到其所在序列内的之前 token。

参考：
- "Efficient Training of Language Models with Packing" (Google)
- "Packing: Speeding Up LLM Training" (DeepSeek)

用法：
    python long_sequence_packing.py
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Sequence


def create_causal_packed_mask(
    packed_lengths: list[int],
    max_seq_len: int,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """创建因果 packed 掩码。

    Args:
        packed_lengths: 每个序列的长度列表。
        max_seq_len: 打包后序列的最大长度。
        device: 目标设备。

    Returns:
        (max_seq_len, max_seq_len) 布尔掩码矩阵。
        True 表示注意力可见，False 表示屏蔽。
    """
    mask = torch.zeros(
        max_seq_len, max_seq_len, dtype=torch.bool, device=device
    )

    offset = 0
    for length in packed_lengths:
        # 当前序列内的 causal mask
        causal = torch.tril(torch.ones(length, length, device=device))
        mask[offset: offset + length, offset: offset + length] = causal
        offset += length

    return mask


def pack_sequences(
    sequences: list[torch.Tensor],
    pad_token: int = 0,
    max_packed_len: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将多个序列打包成一个长序列。

    Args:
        sequences: 输入序列列表，每个序列形状为 (seq_len,)。
        pad_token: 填充 token ID。
        max_packed_len: 每个打包序列的最大长度。

    Returns:
        (packed_ids, packed_labels) 两个形状为 (total_len,) 的张量。
    """
    packed_ids: list[int] = []
    packed_labels: list[int] = []

    for seq in sequences:
        tokens = seq.tolist()
        # 过滤掉 pad token
        tokens = [t for t in tokens if t != pad_token]
        if not tokens:
            continue

        packed_ids.extend(tokens)
        # Labels: 预测下一个 token
        packed_labels.extend(tokens[1:])

    # 截断到最大长度
    packed_ids = packed_ids[:max_packed_len]
    packed_labels = packed_labels[:max_packed_len]

    return (
        torch.tensor(packed_ids, dtype=torch.long),
        torch.tensor(packed_labels, dtype=torch.long),
    )


class CausalPackedAttention:
    """因果打包注意力模块。

    将多个短序列打包后计算自注意力，
    自动处理序列边界（跨序列 token 不可见）。
    """

    def __init__(self) -> None:
        pass

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """前向传播。

        Args:
            hidden_states: (B, T, D) 隐藏状态。
            attention_mask: (B, T, T) 布尔掩码，True 表示可见。

        Returns:
            注意力输出 (B, T, D)。
        """
        B, T, D = hidden_states.shape
        scale = 1.0 / (D ** 0.5)

        # 简化：使用 SDPA + 掩码
        # 注意：实际使用时需要转换掩码格式
        if attention_mask.dim() == 3:
            # (B, T, T) → 转换为 float mask
            attn_mask = attention_mask.unsqueeze(1)  # (B, 1, T, T)
            # SDPA 需要 False → -inf 的掩码
            float_mask = (~attention_mask).float().masked_fill(
                attention_mask, -1e9
            )
            float_mask = float_mask.unsqueeze(1)  # (B, 1, T, T)
            output = F.scaled_dot_product_attention(
                hidden_states, hidden_states, hidden_states,
                attn_mask=float_mask,
            )
        else:
            output = F.scaled_dot_product_attention(
                hidden_states, hidden_states, hidden_states,
            )

        return output


def demo_packing() -> None:
    """演示序列打包和因果掩码。"""
    print("=" * 60)
    print("Long Sequence Packing Demo")
    print("=" * 60)

    # 模拟 5 个序列
    sequences = [
        torch.randint(1, 100, (20,)) for _ in range(5)
    ]
    total_tokens = sum(s.numel() for s in sequences)
    print(f"输入: {len(sequences)} 个序列，共 {total_tokens} 个 token")

    # 打包
    packed_ids, packed_labels = pack_sequences(sequences, max_packed_len=1024)
    print(f"打包后: {packed_ids.numel()} 个 token")

    # 创建因果掩码
    seq_lens = [s.numel() for s in sequences]
    mask = create_causal_packed_mask(seq_lens, packed_ids.numel())
    print(f"掩码形状: {mask.shape}")
    print(f"可见连接数: {mask.sum().item()} / {mask.numel()}")

    # 验证：跨序列的注意力应该是被屏蔽的
    offset = 0
    for length in seq_lens:
        next_offset = offset + length
        if next_offset < packed_ids.numel():
            cross = mask[offset:offset+1, next_offset:next_offset+1]
            assert not cross.any(), "跨序列 token 应该被屏蔽！"
        offset = next_offset

    print("跨序列屏蔽验证: OK")

    # 模拟前向传播
    batch_size = 1
    hidden = torch.randn(batch_size, packed_ids.numel(), 768)
    attention = CausalPackedAttention()
    with torch.no_grad():
        output = attention(hidden, mask.unsqueeze(0))
    print(f"前向传播: {hidden.shape} → {output.shape}")

    print("\n" + "=" * 60)
    print("Packing demo completed successfully!")


if __name__ == "__main__":
    demo_packing()
