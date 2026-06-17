#!/usr/bin/env python3
"""
Action - KV Cache Inference Demo
==================================
演示自回归解码的 KV Cache 优化。

KV Cache 的核心思想：
- 自回归解码时，每个新 token 生成都需要重新计算前面所有 token 的 QKV
- KV Cache 缓存前面 token 的 K 和 V 矩阵
- 只需计算当前 token 的 QKV，复用之前的 K、V
- 推理速度提升可达 10x+

用法：
    python kv_cache_inference.py --demo
"""
from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn as nn


class KVCache:
    """KeyValue Cache 用于加速自回归解码。"""

    def __init__(self, num_heads: int, head_dim: int, max_seq_len: int) -> None:
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """更新 KV Cache 并返回完整的 K、V。"""
        self.keys.append(key_states)
        self.values.append(value_states)

        cat_keys = torch.cat(self.keys, dim=2)
        cat_values = torch.cat(self.values, dim=2)

        return cat_keys, cat_values

    @property
    def length(self) -> int:
        return len(self.keys)

    def reset(self) -> None:
        self.keys.clear()
        self.values.clear()


class AttentionWithKVCache(nn.Module):
    """带 KV Cache 的注意力模块。"""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.wq: nn.Linear = nn.Linear(d_model, d_model, bias=False)
        self.wk: nn.Linear = nn.Linear(d_model, d_model, bias=False)
        self.wv: nn.Linear = nn.Linear(d_model, d_model, bias=False)
        self.wo: nn.Linear = nn.Linear(d_model, d_model)

        self.kv_cache = KVCache(num_heads, self.head_dim, max_seq_len=2048)

    def forward(
        self,
        x: torch.Tensor,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """前向传播。"""
        B, T, _ = x.shape

        q = self.wq(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if use_cache and self.kv_cache.length > 0:
            k_full, v_full = self.kv_cache.update(k[:, :, -1:], v[:, :, -1:])
        else:
            k_full, v_full = k, v
            if use_cache:
                self.kv_cache.update(k, v)

        attn_scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_weights, v_full)

        output = output.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        output = self.wo(output)

        return output, (k, v)

    def reset_cache(self) -> None:
        self.kv_cache.reset()


def demo_kv_cache_speedup() -> None:
    """演示 KV Cache 的加速效果。"""
    print("=" * 60)
    print("KV Cache Speedup Demo")
    print("=" * 60)

    batch_size = 1
    seq_len = 256
    d_model = 512
    num_heads = 8
    head_dim = d_model // num_heads

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    print(f"  Seq len: {seq_len}  |  Batch: {batch_size}  |  D_model: {d_model}")

    def compute_attention_flops(use_kv_cache: bool) -> float:
        if use_kv_cache:
            return 4 * batch_size * head_dim + batch_size * 1 * 1 * head_dim
        else:
            return 2 * batch_size * seq_len * head_dim + 2 * batch_size * seq_len * seq_len

    flops_no_cache = compute_attention_flops(False)
    flops_with_cache = compute_attention_flops(True)
    speedup = flops_no_cache / flops_with_cache if flops_with_cache > 0 else float("inf")

    print(f"\n  FLOPs (无 KV Cache): {flops_no_cache:,.0f}")
    print(f"  FLOPs (有 KV Cache): {flops_with_cache:,.0f}")
    print(f"  加速比: {speedup:.1f}x")

    # 模拟自回归生成 100 步
    print("\n  模拟自回归生成 100 tokens:")
    total_no_cache = 0.0
    total_with_cache = 0.0

    for step in range(1, 101):
        t_no_cache = step * 4 * batch_size * head_dim
        total_no_cache += t_no_cache

        t_with_cache = 4 * batch_size * head_dim
        total_with_cache += t_with_cache

    speedup_overall = total_no_cache / total_with_cache if total_with_cache > 0 else float("inf")
    print(f"  总计算量 (无 KV Cache): {total_no_cache:,.0f}")
    print(f"  总计算量 (有 KV Cache): {total_with_cache:,.0f}")
    print(f"  整体加速比: {speedup_overall:.1f}x")

    print("\n" + "=" * 60)
    print("KV Cache demo completed!")
    print(f"\nKV Cache 在自回归解码中可减少 {speedup_overall:.0f}x 的计算量！")


def demo_kv_cache_with_model() -> None:
    """演示带 KV Cache 的实际模型推理。"""
    print("\n" + "=" * 60)
    print("KV Cache with Attention Module Demo")
    print("=" * 60)

    d_model = 256
    num_heads = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    attn = AttentionWithKVCache(d_model, num_heads).to(device)

    # 前 10 步（有初始序列）
    init_seq_len = 10
    init_input = torch.randn(1, init_seq_len, d_model).to(device)

    with torch.no_grad():
        out1, _ = attn(init_input, use_cache=True)
    print(f"  初始序列 ({init_seq_len} tokens): output shape = {out1.shape}")

    # 逐步生成（有 KV Cache 加速）
    for step in range(1, 6):
        new_token = torch.randn(1, 1, d_model).to(device)
        with torch.no_grad():
            out, _ = attn(new_token, use_cache=True)
        print(f"  第 {step} 步 (1 token): KV Cache length = {attn.kv_cache.length}, "
              f"output shape = {out.shape}")

    attn.reset_cache()
    print("\nKV Cache reset.")
    print("\nKV Cache module demo completed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="KV Cache Inference Demo")
    parser.add_argument("--demo", action="store_true", help="运行速度对比演示")
    parser.add_argument("--module", action="store_true", help="运行模块演示")
    args: Any = parser.parse_args()

    if args.demo:
        demo_kv_cache_speedup()
    elif args.module:
        demo_kv_cache_with_model()
    else:
        print("KV Cache Inference Demo")
        print("用法：")
        print("  python kv_cache_inference.py --demo       # 速度对比演示")
        print("  python kv_cache_inference.py --module     # 模块功能演示")


if __name__ == "__main__":
    main()
