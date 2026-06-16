#!/usr/bin/env python3
"""
MoE Layer 实现（归档版本）
============================
从 step07 和 step08 合并而来，保留最完整的 VisionMoE 实现。
原始位置：step07/model.py + step08/model.py + step08/moe.py

对应路线图 Step 13：MoE 架构与稀疏训练入门
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleRouter(nn.Module):
    """MoE 路由器：输入 → 专家分数 → Top-K 选择。"""
    def __init__(self, d_model, num_experts):
        super().__init__()
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x):
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, k=2, dim=-1)
        return topk_probs, topk_indices


class Expert(nn.Module):
    """每个专家是一个简单的 MLP。"""
    def __init__(self, d_model, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class MoELayer(nn.Module):
    """稀疏 MoE 层。"""
    def __init__(self, d_model, num_experts=8, k=2, aux_loss_weight=0.01):
        super().__init__()
        self.router = SimpleRouter(d_model, num_experts)
        self.experts = nn.ModuleList([
            Expert(d_model, d_model * 4) for _ in range(num_experts)
        ])
        self.k = k
        self.aux_loss_weight = aux_loss_weight

    def forward(self, x):
        B, N, D = x.shape
        probs, indices = self.router(x)

        # 负载均衡辅助损失
        gate_probs = probs.mean(dim=(0, 1))
        aux_loss = torch.mean(gate_probs) * torch.log(torch.mean(gate_probs) + 1e-8)
        aux_loss *= self.aux_loss_weight

        # 激活专家
        outputs = torch.zeros_like(x)
        for i in range(self.k):
            flat_idx = indices[:, :, i].view(-1)
            selected_x = torch.zeros((B * N, D), device=x.device)
            selected_x.scatter_(0, flat_idx.unsqueeze(1).expand(-1, D), x.view(-1, D))

            for exp_id in range(len(self.experts)):
                mask = (flat_idx == exp_id)
                if mask.any():
                    exp_in = selected_x[mask]
                    exp_out = self.experts[exp_id](exp_in)
                    outputs.view(-1, D)[mask] += exp_out * probs[:, :, i].view(-1, 1)[mask]

        return outputs, aux_loss


class MoEBlock(nn.Module):
    """用 MoE 替换标准 Transformer 的 FFN。"""
    def __init__(self, d_model=512, num_heads=8, num_experts=8, d_ff=2048, dropout=0.1, top_k=2, aux_loss_weight=0.01):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight

        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model)
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)
        num_tokens = x_flat.size(0)

        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)

        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)

        # 负载均衡辅助损失（Mixtral/GShard 风格）
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        for k in range(self.top_k):
            expert_counts += torch.bincount(
                topk_indices[:, k], minlength=self.num_experts
            ).float()

        f_i = expert_counts / num_tokens
        P_i = router_probs.mean(dim=0)
        aux_loss = self.num_experts * (f_i * P_i).sum() * self.aux_loss_weight

        # 输出计算
        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            expert_idx = topk_indices[:, k]
            prob_k = topk_probs[:, k]

            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if mask.any():
                    expert_in = x_flat[mask]
                    output[mask] = self.experts[e](expert_in) * prob_k.unsqueeze(-1)[mask]

        output = output.view(batch_size, seq_len, d_model)
        return output, aux_loss


class MultiHeadAttention(nn.Module):
    """标准多头注意力。"""
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size = x.size(0)
        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(attn_output), attn_weights


class TransformerBlockWithMoE(nn.Module):
    """Transformer Block，用 MoE 替换标准 FFN。"""
    def __init__(self, d_model=512, num_heads=8, num_experts=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.moe = MoEBlock(d_model, num_heads, num_experts, d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))

        moe_output, aux_loss = self.moe(x)
        x = self.norm2(x + self.dropout(moe_output))
        return x, attn_weights, aux_loss


class VisionMoE(nn.Module):
    """ViT 的 MoE 版本：每个 TransformerBlock 用 MoE 替代 FFN。"""
    def __init__(self, patch_size=7, d_model=384, num_heads=8, num_layers=6, num_experts=8):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))

        self.transformer = nn.ModuleList([
            TransformerBlockWithMoE(d_model, num_heads, num_experts)
            for _ in range(num_layers)
        ])

        self.mlp_head = nn.Linear(d_model, 10)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed

        attn_weights_list = []
        total_aux_loss = 0.0
        for block in self.transformer:
            x, attn_weights, aux_loss = block(x)
            attn_weights_list.append(attn_weights)
            total_aux_loss += aux_loss

        x = x.mean(dim=1)
        logits = self.mlp_head(x)
        return logits, attn_weights_list, total_aux_loss
