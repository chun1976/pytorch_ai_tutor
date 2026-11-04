"""Value head for PPO — outputs (B, T) value estimates per token position."""
from __future__ import annotations

import torch
import torch.nn as nn

from _step11 import DecoderOnlyLM  # type: ignore


class ValueHead(nn.Module):
    """在 DecoderOnlyLM backbone 上附加逐位置标量价值头。

    输出 (B, T)，每个位置一个 value，用于 GAE 计算。
    """

    def __init__(self, backbone: DecoderOnlyLM) -> None:
        super().__init__()
        self.backbone = backbone
        config = backbone.config
        self.head = nn.Linear(config.d_model, 1)

    def forward(self, input_ids: torch.Tensor, prompt_lens: torch.Tensor) -> torch.Tensor:
        """前向传播，返回每个位置的 value (B, T)。"""
        x = self.backbone.embed(input_ids)
        x = self.backbone.dropout(x)
        for block in self.backbone.blocks:
            x = block(x)
        x = self.backbone.norm(x)  # (B, T, d_model)
        return self.head(x).squeeze(-1)  # (B, T)
