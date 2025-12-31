
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, List


# ------------------- 3. Vision Transformer 模型（完整 OOP 实现） -------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        
        Q = self.q_linear(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        K = self.k_linear(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        V = self.v_linear(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        
        context = context.transpose(1, 2).contiguous().view(B, N, -1)
        return self.out_linear(context), attn


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, attn_weights


class VisionTransformer(nn.Module):
    def __init__(self, patch_size: int, d_model: int, num_heads: int, 
                 num_layers: int, num_classes: int = 10, dropout: float = 0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model))
        
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout) 
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # Patch + Position Embedding
        x = self.patch_embed(x)                     # (B, d, 4, 4)
        x = x.flatten(2).transpose(1, 2)            # (B, 16, d)
        x = x + self.pos_embed
        
        attn_weights_list = []
        for block in self.blocks:
            x, attn = block(x)
            attn_weights_list.append(attn)
            
        x = self.norm(x.mean(dim=1))  # Global average pooling
        logits = self.head(x)
        return logits, attn_weights_list