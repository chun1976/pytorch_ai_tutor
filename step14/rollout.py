"""Rollout and log-prob utilities for PPO / GRPO training.

Functions:
    sample_responses   — 自回归采样生成回复
    sequence_logprobs  — 计算每条序列的 mean completion log-prob 及 per-token logprobs
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from _step11 import DecoderOnlyLM, SimpleTokenizer  # type: ignore


# ============================================================
# 1. 采样生成
# ============================================================
def sample_responses(
    policy: DecoderOnlyLM,
    tokenizer: SimpleTokenizer,
    prompts: list[str],
    max_new_tokens: int = 24,
    temperature: float = 1.0,
    top_k: int | None = None,
    device: str = "cpu",
) -> Tuple[list[list[int]], list[str]]:
    """对一批 prompt 文本采样生成回复。

    Args:
        policy:          策略模型（eval 模式）
        tokenizer:       已训练的 tokenizer
        prompts:         提示文本列表
        max_new_tokens:  最大新生成 token 数
        temperature:     采样温度
        top_k:           top-k 过滤（None 表示不使用）
        device:          设备

    Returns:
        (response_ids, response_texts)
          - response_ids:  list[list[int]]，每个元素是生成的完整 token ID 序列（含 prompt）
          - response_texts: list[str]，解码后的文本
    """
    policy.eval()
    all_ids: list[list[int]] = []
    all_texts: list[str] = []

    with torch.no_grad():
        for prompt_text in prompts:
            ids = tokenizer.encode(prompt_text)
            input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
            generated = policy.generate(
                input_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            gen_ids = generated[0].tolist()
            # 只返回 completion 部分：调用方会自行拼接 prompt，
            # 若这里返回含 prompt 的完整序列会造成 prompt 重复。
            completion_ids = gen_ids[len(ids):]
            all_ids.append(completion_ids)
            all_texts.append(tokenizer.decode(completion_ids))

    return all_ids, all_texts


# ============================================================
# 2. 序列 log-prob（复用 step13 DPO 的 mask 约定）
# ============================================================
def sequence_logprobs(
    model: DecoderOnlyLM,
    input_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    pad_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """计算每条序列的 mean completion log-prob 和 per-token logprobs。

    Args:
        model:       DecoderOnlyLM（训练或 eval 模式均可）
        input_ids:   (B, T) token IDs
        prompt_lens: (B,) 或 (B,1) 每个样本的 prompt token 数
        pad_id:      padding token ID（默认为 0）

    Returns:
        mean_logprobs: (B,)  completion 区间的平均 log-prob
        token_logprobs: (B, T) 每个位置的 log-prob（仅 completion 位置有效，prompt 位置为 -inf）
    """
    B, T = input_ids.shape
    # 统一 prompt_lens 形状为 (B,)
    prompt_lens = prompt_lens.reshape(-1).to(input_ids.device)

    result = model(input_ids)
    logits = result["logits"]  # (B, T, V)

    log_probs = F.log_softmax(logits, dim=-1)  # (B, T, V)

    # 位置 t 的 logits 预测 token t+1：shift 对齐
    shifted_log_probs = log_probs[:, :-1, :]        # (B, T-1, V)
    shifted_targets = input_ids[:, 1:]              # (B, T-1)

    target_logprobs = shifted_log_probs.gather(
        2, shifted_targets.unsqueeze(-1)
    ).squeeze(-1)  # (B, T-1)

    # completion 从 prompt 最后一个 token 之后开始
    # completion token 下标 P..T-1，对应 shifted 位置 P-1..T-2
    arange = torch.arange(T - 1, device=input_ids.device).unsqueeze(0)  # (1, T-1)
    prompt_exp = prompt_lens.unsqueeze(1)                                 # (B, 1)
    mask = (arange >= (prompt_exp - 1)).float()                          # (B, T-1)

    # 排除 padding token
    target_not_pad = (shifted_targets != pad_id).float()
    effective_mask = mask * target_not_pad
    num_effective = effective_mask.sum(dim=1).clamp(min=1)               # (B,)

    mean_logprobs = (target_logprobs * effective_mask).sum(dim=1) / num_effective  # (B,)

    # 构造 (B, T) 的 per-token logprobs：completion 位置放有效值，其余 -inf
    # target_logprobs: (B, T-1)，位置 j 对应预测 input_ids[:, j+1]
    # completion 位置 t >= prompt_len，对应 target_logprobs[:, t-1]
    token_lp_full = torch.full((B, T), float("-inf"), dtype=torch.float32, device=input_ids.device)
    # 只在 completion 且非 padding 的位置填入有效 logprob
    token_lp_full[:, 1:] = torch.where(
        effective_mask > 0.5,
        target_logprobs,
        torch.tensor(float("-inf"), dtype=torch.float32, device=input_ids.device),
    )
    token_lp = token_lp_full

    return mean_logprobs, token_lp


# ============================================================
# 3. GAE（Generalized Advantage Estimation）
# ============================================================
def compute_gae(
    values: torch.Tensor,      # (B, T) 价值估计
    rewards: torch.Tensor,     # (B, T) 即时奖励（completion 位置有值，其余 0）
    masks: torch.Tensor,       # (B, T) completion mask（1=有效位置）
    gamma: float = 1.0,
    lambda_: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """计算 GAE advantage 和 return。

    Args:
        values:    (B, T) 每个位置的 value 估计
        rewards:   (B, T) 每个位置的即时奖励
        masks:     (B, T) 有效位置 mask（1=参与计算）
        gamma:     折扣因子
        lambda_:   GAE 平滑参数

    Returns:
        advantages: (B, T) GAE advantage
        returns:    (B, T) 回报（用于 value loss）
    """
    B, T = values.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=values.device)

    # next value / next mask：最后一个位置之后视为 0
    zeros = torch.zeros(B, 1, device=values.device)
    next_values = torch.cat([values[:, 1:], zeros], dim=1)
    next_masks = torch.cat([masks[:, 1:], zeros], dim=1)

    for t in reversed(range(T)):
        # δ_t = r_t + γ * V_{t+1} * mask_{t+1} - V_t
        delta = rewards[:, t] + gamma * next_values[:, t] * next_masks[:, t] - values[:, t]
        last_gae = delta + gamma * lambda_ * last_gae * next_masks[:, t]
        advantages[:, t] = last_gae * masks[:, t]

    returns = values + advantages
    return advantages, returns
