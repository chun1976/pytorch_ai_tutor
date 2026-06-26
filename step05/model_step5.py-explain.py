# model_step5.py（教学注释版）
# Step 5 最终完整版：自动 FlashAttention + 正确 RoPE + 可视化兼容
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Sequence


'''
1. MultiHeadAttention — 与 step03 的区别
   step05 的主要改进：
   - 使用 F.scaled_dot_product_attention 自动选择 FlashAttention
   - 移除了 W_q/W_k/W_v 中的 bias（注意力机制不需要 bias）
   - 支持 return_attn 参数用于可视化注意力权重
   - 手动计算注意力权重（当使用 FlashAttention 时无法直接获取）
'''
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 384, num_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        '''
        2. 移除 bias 的原因
           在注意力机制中，Q/K/V 投影不需要 bias：
           - 后续有 LayerNorm，bias 的效果被消除
           - 移除 bias 可以减少参数量和计算量
           - 原始 Transformer 论文中也没有使用 bias
        '''
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o: nn.Linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N, _ = x.shape

        q = self.W_q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)
        k = self.W_k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        '''
        3. FlashAttention（自动）
           F.scaled_dot_product_attention 是 PyTorch 2.0+ 提供的函数，
           它会自动选择最优的实现：
           - 如果有兼容的 GPU 且安装了 flash-attn：使用 FlashAttention（最快）
           - 否则：使用标准的 dot-product attention
           
           参数说明：
           - dropout_p=0.0：不丢弃注意力权重
           - is_causal=False：非因果注意力（ViT 不需要掩码）
           
           FlashAttention 的优势：
           - 减少显存占用：O(N) 而非 O(N^2)
           - 更快：利用 GPU 的 HBM 和 SRAM 层次结构
           - 数值稳定：避免 softmax 的大数问题
        '''
        attn_output = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, self.d_model)
        output = self.W_o(attn_output)

        if return_attn:
            '''
            4. 手动计算注意力权重（用于可视化）
               FlashAttention 不返回注意力权重，所以需要手动计算。
               这只在可视化时使用，训练时不需要。
            '''
            attn_scores = (q @ k.transpose(-2, -1)) * self.scale
            attn_weights = F.softmax(attn_scores, dim=-1)  # (B, H, N, N)
            return output, attn_weights

        return output, None


'''
5. VisionTransformerStep5 — 与 step03 的主要区别
   - 支持 RoPE（旋转位置编码）
   - 使用 Pre-LN 架构（LayerNorm 在子层之前）
   - 更紧凑的代码结构（内联 Transformer block）
'''
class VisionTransformerStep5(nn.Module):
    def __init__(
        self,
        patch_size: int = 7,
        d_model: int = 384,
        num_heads: int = 8,
        num_layers: int = 6,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope

        self.patch_embed: nn.Conv2d = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.num_patches = num_patches

        # 位置编码
        if not use_rope:
            '''
            6. 传统可学习位置编码
               与 step03 相同，使用可学习的嵌入向量。
               参数量：1 x num_patches x d_model
            '''
            self.pos_embed: nn.Parameter = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        else:
            self.pos_embed = None
            '''
            7. RoPE（Rotary Positional Embedding）
               RoPE 是将位置编码注入 Transformer 的另一种方式。
               与可学习位置编码不同，RoPE 不直接加到 token embedding 上，
               而是通过旋转 Q 和 K 向量来编码相对位置信息。
               
               优势：
               - 天然支持相对位置编码
               - 可以外推到训练时未见过的序列长度
               - 在语言模型中表现优异（LLaMA、PaLM 等都用 RoPE）
               
               实现原理：
               - 将 Q 和 K 的每两个相邻维度看作复数
               - 乘以旋转矩阵 e^(i * theta * m)（m 是位置）
               - 旋转后的 Q 和 K 的点积自然包含位置信息
            '''
            # RoPE 预计算 cos/sin
            inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            t = torch.arange(num_patches).float()
            freqs = torch.outer(t, inv_freq)  # (N, head_dim//2)
            cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, N, head_dim//2)
            sin = freqs.sin().unsqueeze(0).unsqueeze(0)
            self.register_buffer('cos', cos)
            self.register_buffer('sin', sin)

        '''
        8. Transformer blocks — Pre-LN 架构
           与 step03 的 Post-LN 不同，step05 使用 Pre-LN：
           x -> LayerNorm -> Sublayer -> Add -> LayerNorm -> Sublayer -> Add
           
           Pre-LN 的优势：
           - 训练更稳定，尤其是深层网络
           - 通常不需要学习率预热（warmup）
           - Gradient flow 更好
           
           每个 block 包含：
           - LayerNorm + MultiHeadAttention + Residual
           - LayerNorm + FFN + Residual
        '''
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(d_model),
                MultiHeadAttention(d_model, num_heads),
                nn.LayerNorm(d_model),
                nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Linear(d_model * 4, d_model)
                )
            ]) for _ in range(num_layers)
        ])

        self.norm: nn.LayerNorm = nn.LayerNorm(d_model)
        self.head: nn.Linear = nn.Linear(d_model, 10)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        '''
        9. 应用 RoPE
           x 的形状: (B, H, N, D)
           将每两个相邻维度看作一对，应用旋转：
           [x_{2i}, x_{2i+1}] -> [x_{2i}*cos - x_{2i+1}*sin, x_{2i}*sin + x_{2i+1}*cos]
        '''
        x1 = x[..., :self.head_dim//2]
        x2 = x[..., self.head_dim//2:]
        cos = self.cos[..., :x.shape[2], :]  # (1, 1, N, D//2)
        sin = self.sin[..., :x.shape[2], :]
        x_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return x_rot

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, C)

        if not self.use_rope:
            x = x + self.pos_embed

        attn_weights: torch.Tensor | None = None
        for ln1, attn, ln2, ff in self.blocks:
            residual = x
            x = ln1(x)

            q = attn.W_q(x).view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)
            k = attn.W_k(x).view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)
            v = attn.W_v(x).view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

            if self.use_rope:
                q = self._apply_rope(q)
                k = self._apply_rope(k)

            x, attn_w = attn(x, return_attn=return_attn)
            if return_attn and attn_w is not None:
                attn_weights = attn_w  # (B, H, N, N)

            x = residual + x
            x = x + ff(ln2(x))

        x = self.norm(x).mean(1)
        logits = self.head(x)
        return logits, attn_weights
