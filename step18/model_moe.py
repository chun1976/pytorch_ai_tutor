#!/usr/bin/env python3
"""Step 18: dense GPT vs MoE GPT, with *matched activated* FFN parameters.

The fair comparison is not "same total parameters" — a 4-expert MoE has ~2× the
weights for the same FLOPs per token. Here the dense FFN width equals
``top_k × expert_hidden``, so:

    dense FFN:     d → 2·h → d
    MoE FFN:       4 experts d → h → d, 2 active per token  (≈ same FLOPs)

and the MoE simply has 2× the stored weights. ``param_report`` prints both
numbers so no result can be read as "free capacity".
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe import MoEFFN

_STEP12 = Path(__file__).resolve().parent.parent / "step12"


def step12_model_module():
    """Load ``step12/model.py`` under a private name (shared with Step 17)."""
    if "step12_model" in sys.modules:
        return sys.modules["step12_model"]
    spec = importlib.util.spec_from_file_location("step12_model", _STEP12 / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step12_model"] = module
    spec.loader.exec_module(module)
    return module


_STEP12_MODEL = step12_model_module()
GPT = _STEP12_MODEL.GPT
GPTConfig = _STEP12_MODEL.GPTConfig


# ---------------------------------------------------------------------------
# MoE GPT
# ---------------------------------------------------------------------------
class MoEGPT(GPT):
    """Step 12 GPT with every block's FFN replaced by a sparse MoE."""

    def __init__(
        self,
        config,
        n_experts: int = 4,
        top_k: int = 2,
        expert_hidden: int = 128,
        capacity_factor: float = 1.25,
        aux_weight: float = 0.01,
    ) -> None:
        super().__init__(config)
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_hidden = expert_hidden
        self.aux_weight = aux_weight
        for block in self.blocks:
            block.ff = MoEFFN(
                config.d_model,
                n_experts=n_experts,
                top_k=top_k,
                expert_hidden=expert_hidden,
                capacity_factor=capacity_factor,
                aux_weight=aux_weight,
            )

    # -- diagnostics -------------------------------------------------------
    def aux_loss(self) -> torch.Tensor:
        """Sum of the per-layer load-balancing losses from the last forward."""
        total = None
        for block in self.blocks:
            value = block.ff.last_aux
            total = value if total is None else total + value
        return total if total is not None else torch.zeros((), device=self.embed.weight.device)

    def routing_stats(self) -> list[dict]:
        return [block.ff.last_stats.as_dict() for block in self.blocks]

    @torch.no_grad()
    def update_balance(self, gamma: float) -> None:
        """Auxiliary-loss-free expert balancing (DeepSeek-V3 style)."""
        for block in self.blocks:
            block.ff.update_balance_bias(gamma)

    # -- forward -----------------------------------------------------------
    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> dict:
        logits = super().forward(input_ids)["logits"]
        aux = self.aux_loss()

        ce_loss = None
        loss = None
        if labels is not None:
            ce_loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss = ce_loss + self.aux_weight * aux
        return {"logits": logits, "loss": loss, "ce_loss": ce_loss, "aux_loss": aux}


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def base_config(
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    vocab_size: int = 1114,
    seq_len: int = 128,
    ffn_hidden: int | None = None,
    n_kv_heads: int | None = None,
):
    return GPTConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads or max(1, n_heads // 2),
        n_layers=n_layers,
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        ffn_hidden=ffn_hidden,
        dropout=0.0,
    )


def build_pair(
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    vocab_size: int = 1114,
    seq_len: int = 128,
    n_experts: int = 4,
    top_k: int = 2,
    expert_hidden: int = 128,
    capacity_factor: float = 1.25,
    aux_weight: float = 0.01,
    seed: int = 0,
):
    """Return (dense, moe) with matched activated FFN parameters."""
    dense_hidden = top_k * expert_hidden
    dense_config = base_config(d_model, n_heads, n_layers, vocab_size, seq_len, dense_hidden)

    torch.manual_seed(seed)
    dense = GPT(dense_config)

    torch.manual_seed(seed + 1)
    moe = MoEGPT(
        dense_config,
        n_experts=n_experts,
        top_k=top_k,
        expert_hidden=expert_hidden,
        capacity_factor=capacity_factor,
        aux_weight=aux_weight,
    )
    return dense, moe


# ---------------------------------------------------------------------------
# Parameter accounting
# ---------------------------------------------------------------------------
def param_report(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    if not isinstance(model, MoEGPT):
        return {"total": total, "activated": total, "expert_stored": 0, "router": 0,
                "activated_ffn_per_token": _dense_ffn_params(model)}

    expert_total = 0
    router_total = 0
    for block in model.blocks:
        expert_total += block.ff.expert_params()
        router_total += sum(p.numel() for p in block.ff.router.parameters())

    share = model.top_k / model.n_experts
    activated = total - expert_total + int(expert_total * share)
    per_layer_active = 0
    for block in model.blocks:
        per_layer_active += int(block.ff.expert_params() * share)
    return {
        "total": total,
        "activated": activated,
        "expert_stored": expert_total,
        "router": router_total,
        "activated_ffn_per_token": per_layer_active,
    }


def _dense_ffn_params(model) -> int:
    return sum(
        p.numel() for block in model.blocks for p in block.ff.parameters()
    )
