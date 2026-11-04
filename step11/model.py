#!/usr/bin/env python3
"""
Step 11：Decoder-only 语言模型 + LoRA 低秩适配
==================================================
本模块实现了一个纯 PyTorch 的因果语言模型（Causal Language Model），
并集成了 LoRA（Low-Rank Adaptation）低秩适配层。

核心组件：
- DecoderOnlyLMConfig：模型配置（dataclass）
- CausalSelfAttention：因果自注意力（RoPE 位置编码 + 因果掩码）
- DecoderBlock：Decoder-only Transformer 块（预归一化 + 残差连接）
- DecoderOnlyLM：完整的因果语言模型（嵌入 + 解码块 + LM head）
- LoRALinear：LoRA 低秩适配线性层（零初始化，可训练）

设计原则：
- 纯 PyTorch 实现，不依赖 transformers/peft 库
- LoRA 层默认零初始化，不影响前向传播的初始行为
- 支持开关 LoRA（apply_lora=True/False）
- 参数量控制在 5M 以内，适合 CPU 训练演示

参考论文：
- LoRA: https://arxiv.org/abs/2106.09685
- RoPE: https://arxiv.org/abs/2104.09864
- FlashAttention: https://arxiv.org/abs/2205.14135
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 配置类
# ============================================================
@dataclass(frozen=True, slots=True)
class DecoderOnlyLMConfig:
    """Decoder-only 语言模型配置。

    所有超参数均可调，用于系统性地探索模型规模与训练效果的关系。
    """
    d_model: int = 256          # 隐藏层维度
    n_heads: int = 8            # 注意力头数
    n_layers: int = 4           # Transformer 层数
    vocab_size: int = 5025      # 词汇表大小（字符级 tokenizer）
    max_seq_len: int = 512      # 最大序列长度
    lora_rank: int = 4          # LoRA 低秩维度
    lora_alpha: float = 8.0     # LoRA 缩放因子
    lora_dropout: float = 0.1   # LoRA dropout 率（仅用于 LoRA 分支）
    dropout: float = 0.1        # 通用 dropout 率（attention / FFN / embedding）
    apply_lora: bool = False    # 是否启用 LoRA
    ffn_hidden: int | None = None  # FFN 隐层维度（None = auto: round(8*d/3/64)*64）

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model 必须能被 n_heads 整除"
        assert self.lora_rank > 0, "LoRA rank 必须为正整数"
        assert self.lora_alpha > 0, "LoRA alpha 必须为正数"
        assert 0 <= self.dropout < 1, "dropout 必须在 [0, 1) 范围内"


# ============================================================
# 2. LoRA 低秩适配线性层
# ============================================================
class LoRALinear(nn.Module):
    """LoRA 低秩适配线性层。

    核心思想：将权重的更新量 ΔW 分解为两个低秩矩阵的乘积：
        ΔW = B @ A，其中 B ∈ R^(d × r), A ∈ R^(r × k), r ≪ min(d, k)

    初始化策略：
        - lora_A: 随机初始化（高斯分布）
        - lora_B: 零初始化
        因此 ΔW = 0，前向传播等价于原始线性层，不改变初始行为。

    前向传播：
        output = W @ x + (alpha / rank) * lora_B(lora_A(x))

    Args:
        in_features: 输入特征维度
        out_features: 输出特征维度
        rank: LoRA 低秩维度 r
        alpha: LoRA 缩放因子 α
        dropout: Dropout 概率（作用于 lora_A 的输出）
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        # 基础线性层（训练时冻结）
        self.base_linear = nn.Linear(in_features, out_features, bias=True)

        # LoRA 低秩矩阵
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 初始化：A 高斯，B 零
        nn.init.normal_(self.lora_A.weight, std=math.sqrt(2.0 / in_features))
        nn.init.zeros_(self.lora_B.weight)

        # 冻结基础层参数
        self.base_linear.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：基础线性 + LoRA 低秩修正。

        Args:
            x: 输入张量 (..., in_features)

        Returns:
            输出张量 (..., out_features)
        """
        base_out = self.base_linear(x)
        lora_out = self.lora_B(self.dropout(self.lora_A(x)))
        return base_out + self.scale * lora_out

    def trainable_params(self) -> list[nn.Parameter]:
        """返回可训练的 LoRA 参数（仅 A 和 B，不含 base）。"""
        return list(self.lora_A.parameters()) + list(self.lora_B.parameters())

    def merge_and_unload(self) -> nn.Linear:
        """合并 LoRA 权重到基础层，卸载 LoRA 层。

        用于推理时加速：将 W + scale * B @ A 合并为单个线性层。
        由于 LoRA 没有 bias，合并后的 bias 就是 base_linear.bias（clone）。

        Returns:
            合并后的 nn.Linear 实例
        """
        lora_update = self.scale * (
            self.lora_B.weight.float() @ self.lora_A.weight.float()
        )
        merged_weight = (self.base_linear.weight.float() + lora_update).to(
            self.base_linear.weight.dtype
        )

        # LoRA 无 bias，直接 clone base 的 bias（可能为 None）
        if self.base_linear.bias is not None:
            merged_bias = self.base_linear.bias.clone()
        else:
            merged_bias = None

        merged = nn.Linear(self.in_features, self.out_features, bias=merged_bias is not None)
        merged.weight.data = merged_weight
        if merged_bias is not None:
            merged.bias.data = merged_bias
        return merged


# ============================================================
# 3. 因果自注意力模块（含 RoPE 位置编码）
# ============================================================
class CausalSelfAttention(nn.Module):
    """带 RoPE 位置编码的因果自注意力机制。

    与 encoder 的 MultiHeadAttention 不同，此处：
    - 使用因果掩码（causal mask），每个 token 只能看到自身及之前的 token
    - 使用 RoPE（Rotary Positional Encoding），通过旋转矩阵注入位置信息
    - 使用 F.scaled_dot_product_attention 的 is_causal 参数

    Args:
        config: 模型配置
    """

    def __init__(self, config: DecoderOnlyLMConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.scale = self.head_dim ** -0.5

        # Q/K/V 投影（无偏置，匹配 step05 模式）
        self.W_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_k = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_v = nn.Linear(config.d_model, config.d_model, bias=False)

        # 输出投影
        self.W_o = nn.Linear(config.d_model, config.d_model)

        # Dropout（使用 config.dropout，而非 lora_dropout）
        self.attn_dropout = nn.Dropout(config.dropout)

        # RoPE 位置编码（预计算 cos/sin）
        self._build_rope_buffers(config.max_seq_len)

        # LoRA 适配（可选）
        self.apply_lora = config.apply_lora
        if config.apply_lora:
            self.lora_Q = LoRALinear(
                config.d_model, config.d_model,
                rank=config.lora_rank, alpha=config.lora_alpha,
                dropout=config.lora_dropout,
            )
            self.lora_K = LoRALinear(
                config.d_model, config.d_model,
                rank=config.lora_rank, alpha=config.lora_alpha,
                dropout=config.lora_dropout,
            )
            self.lora_V = LoRALinear(
                config.d_model, config.d_model,
                rank=config.lora_rank, alpha=config.lora_alpha,
                dropout=config.lora_dropout,
            )

    def _build_rope_buffers(self, max_seq_len: int) -> None:
        """预计算 RoPE 的 cos/sin 缓冲张量。

        RoPE 公式：
            pos_emb(i) = [cos(θ^(-2i/d) * t), sin(θ^(-2i/d) * t)] ⊗ x

        Args:
            max_seq_len: 最大序列长度
        """
        inv_freq = 1.0 / (10000 ** (
            torch.arange(0, self.head_dim, 2).float() / self.head_dim
        ))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (max_seq_len, head_dim)

        # cos/sin 只取 head_dim//2 部分，用于与 x1/x2 广播
        self.register_buffer('rope_cos', emb.cos().unsqueeze(0).unsqueeze(0))  # (1, 1, T, D)
        self.register_buffer('rope_sin', emb.sin().unsqueeze(0).unsqueeze(0))

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        """应用 RoPE 位置编码到输入张量。

        Args:
            x: (B, num_heads, seq_len, head_dim)

        Returns:
            旋转后的张量 (B, num_heads, seq_len, head_dim)
        """
        # x: (B, H, T, D) -> 取前 D/2 和后 D/2
        x1 = x[..., : self.head_dim // 2]  # (B, H, T, D/2)
        x2 = x[..., self.head_dim // 2:]    # (B, H, T, D/2)
        cos = self.rope_cos[..., : x.size(2), : self.head_dim // 2]  # (1, 1, T, D/2)
        sin = self.rope_sin[..., : x.size(2), : self.head_dim // 2]

        out = torch.cat([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos,
        ], dim=-1)
        return out

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量 (B, T, d_model)
            attention_mask: 可选的注意力掩码（因果掩码由 is_causal=True 自动处理）

        Returns:
            注意力输出 (B, T, d_model)
        """
        B, T, _ = x.shape

        # Q/K/V 投影
        base_q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)      # (B, H, T, D)
        base_k = self.W_k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        base_v = self.W_v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # LoRA 修正必须在 RoPE 之前叠加：
        #   q = (W_q + ΔW_q) x, 然后再做 RoPE
        # 若先 RoPE 再加 LoRA，等价于让 LoRA 输出绕过位置编码，
        # 既不符合 LoRA 的数学定义，也无法在推理时折叠。
        if self.apply_lora:
            q = base_q + self.lora_Q(x).view(
                B, T, self.n_heads, self.head_dim
            ).transpose(1, 2)
            k = base_k + self.lora_K(x).view(
                B, T, self.n_heads, self.head_dim
            ).transpose(1, 2)
            v = base_v + self.lora_V(x).view(
                B, T, self.n_heads, self.head_dim
            ).transpose(1, 2)
        else:
            q, k, v = base_q, base_k, base_v

        # 应用 RoPE 位置编码到 Q 和 K
        q = self._apply_rope(q)
        k = self._apply_rope(k)

        # 使用 PyTorch 2.x 的 SDPA，is_causal=True 自动施加下三角掩码
        attn_output = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=True
        )

        # 合并头并投影
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.attn_dropout(self.W_o(attn_output))

    def trainable_params(self) -> list[nn.Parameter]:
        """返回可训练的 LoRA 参数。"""
        if not self.apply_lora:
            return []
        return (
            self.lora_Q.trainable_params()
            + self.lora_K.trainable_params()
            + self.lora_V.trainable_params()
        )


# ============================================================
# 4. Gated SwiGLU FFN（LLaMA 风格）
# ============================================================
class _GatedSwiGLU(nn.Module):
    """Gated SwiGLU 前馈网络。

    公式：y = w2( SiLU(w1(x)) ⊗ w3(x) )
    其中 ⊗ 表示逐元素乘法，w1/w3 共享输入投影，w2 为输出投影。
    隐层维度 h 默认按 LLaMA 约定：round(8*d/3/64)*64。

    Args:
        d_model: 输入/输出维度
        d_ff: 隐层维度
        dropout: Dropout 概率
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)   # 输入门 1
        self.w3 = nn.Linear(d_model, d_ff, bias=False)   # 输入门 2
        self.w2 = nn.Linear(d_ff, d_model, bias=False)   # 输出投影
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(F.silu(self.w1(x)) * self.w3(x)))

    def trainable_params(self) -> list[nn.Parameter]:
        """返回可训练参数列表。"""
        return list(self.parameters())


# ============================================================
# 5. Decoder-only Transformer 块
# ============================================================
class DecoderBlock(nn.Module):
    """Decoder-only Transformer 块（预归一化 + 残差连接）。

    结构：
        x = x + attn(LN1(x))
        x = x + ff(LN2(x))

    与前向传播（step10 的 encoder block）的区别：
    - 使用预归一化（Pre-LayerNorm），而非后归一化
    - 使用因果自注意力（而非全连接自注意力）
    - FFN 使用 SwiGLU 激活（比 GELU 效果更好）

    Args:
        config: 模型配置
    """

    def __init__(self, config: DecoderOnlyLMConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)

        # FFN：Gated SwiGLU（LLaMA 风格）
        #   h = round(8*d/3/64)*64   （LLaMA 隐层对齐约定）
        #   y = w2( SiLU(w1(x)) * w3(x) )
        if config.ffn_hidden is not None:
            d_ff = config.ffn_hidden
        else:
            d_ff = round(8 * config.d_model / 3 / 64) * 64
        self.ff = _GatedSwiGLU(config.d_model, d_ff, dropout=config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量 (B, T, d_model)

        Returns:
            输出张量 (B, T, d_model)
        """
        # 残差连接 + 自注意力
        x = x + self.attn(self.norm1(x))
        # 残差连接 + FFN
        x = x + self.ff(self.norm2(x))
        return x

    def trainable_params(self) -> list[nn.Parameter]:
        """返回可训练的 LoRA 参数。"""
        return self.attn.trainable_params()


# ============================================================
# 5. Decoder-only 语言模型
# ============================================================
class DecoderOnlyLM(nn.Module):
    """完整的 Decoder-only 因果语言模型。

    架构：
        input_ids → Embedding → Dropout → DecoderBlocks → LayerNorm → LM Head → logits

    与 Encoder 模型（step03/05/10）的关键区别：
    - Decoder-only（而非 Encoder）
    - 因果掩码（每个 token 只能看到之前和当前的 token）
    - RoPE 位置编码（而非绝对位置编码）
    - 输出是下一个 token 的 logits（而非类别分数）

    Args:
        config: 模型配置

    Example:
        >>> config = DecoderOnlyLMConfig(d_model=128, n_heads=4, n_layers=2)
        >>> model = DecoderOnlyLM(config)
        >>> input_ids = torch.randint(0, config.vocab_size, (2, 16))
        >>> logits = model(input_ids)  # (2, 16, vocab_size)
        >>> loss = model(input_ids, labels=input_ids)  # 标量 loss
    """

    def __init__(self, config: DecoderOnlyLMConfig) -> None:
        super().__init__()
        self.config = config

        # Token 嵌入层
        self.embed = nn.Embedding(config.vocab_size, config.d_model)

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # Decoder blocks
        self.blocks = nn.ModuleList([
            DecoderBlock(config) for _ in range(config.n_layers)
        ])

        # 最终归一化
        self.norm = nn.LayerNorm(config.d_model)

        # LM Head（将隐藏状态映射到词汇表空间）
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # 权重共享：lm_head 的权重与嵌入层共享
        self.embed.weight = self.lm_head.weight

        # 初始化
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """初始化模型权重。

        - Linear/Embedding: Xavier uniform
        - LayerNorm: 权重为 1，偏置为 0
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.xavier_uniform_(module.weight)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """前向传播。

        Args:
            input_ids: 输入 token IDs (B, T)
            labels: 可选的目标 token IDs（用于计算损失）。
                    如果提供，使用 teacher forcing 计算交叉熵损失。

        Returns:
            dict with:
                - 'logits': (B, T, vocab_size) 预测的下一个 token 分布
                - 'loss': (scalar) 如果提供 labels，否则为 None
        """
        B, T = input_ids.shape

        # Token 嵌入
        x = self.embed(input_ids)  # (B, T, d_model)
        x = self.dropout(x)

        # Decoder blocks
        for block in self.blocks:
            x = block(x)

        # 最终归一化
        x = self.norm(x)  # (B, T, d_model)

        # LM Head → logits
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # 如果提供了 labels，计算损失
        loss = None
        if labels is not None:
            # Teacher forcing：用位置 t 的 logits 预测位置 t+1 的 token
            # 因此 logits 需去掉最后一个位置，labels 需去掉第一个位置
            logits_flat = logits[:, :-1, :].reshape(-1, logits.size(-1))
            labels_flat = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=-1)

        return {'logits': logits, 'loss': loss}

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """自回归生成（teacher forcing 模式）。

        每次生成一个新 token，将其追加到输入序列末尾。

        Args:
            input_ids: 起始 token IDs (B, T_prompt)
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度（越低越确定）
            top_k: Top-k 采样（None 表示不使用）

        Returns:
            完整的序列 (B, T_prompt + max_new_tokens)
        """
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            # 如果序列太长，截断到 max_seq_len
            crop_seq = min(generated.size(1), self.config.max_seq_len)
            x_crop = generated[:, :crop_seq]

            # 前向传播获取最后一个位置的 logits
            result = self.forward(x_crop)
            logits = result['logits']  # (B, crop_seq, vocab_size)
            logits = logits[:, -1, :]  # (B, vocab_size) — 最后一个 token

            # 可选：Top-k 过滤
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float('-inf')

            # 温度缩放 + softmax（temperature<=0 时使用贪心解码）
            if temperature <= 0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            generated = torch.cat([generated, idx_next], dim=1)

        return generated

    def param_count(self) -> int:
        """返回模型总参数量。

        Returns:
            参数量（整数）
        """
        return sum(p.numel() for p in self.parameters())

    def trainable_param_count(self) -> int:
        """返回可训练参数量（含 LoRA 参数）。

        当 apply_lora=True 时，这远小于总参数量。
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_lora_trainable_params(self) -> list[nn.Parameter]:
        """获取所有 LoRA 可训练参数。

        用于构建只更新 LoRA 参数的优化器。
        """
        trainable = []
        for block in self.blocks:
            trainable.extend(block.trainable_params())
        return trainable

    def freeze_non_lora(self) -> None:
        """冻结除 LoRA A/B 之外的所有参数。

        不能按名字是否含 "lora" 判断：``lora_Q.base_linear`` 名字里也含
        "lora"，但它必须冻结。这里按模块类型精确处理。
        """
        if not self.config.apply_lora:
            return
        self.requires_grad_(False)
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad_(True)
                module.lora_B.requires_grad_(True)
