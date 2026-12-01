#!/usr/bin/env python3
"""Step 18: Mixture-of-Experts layer from scratch.

Components:
  - Router       : linear gate → softmax → top-k, weights renormalised over k
  - Expert       : SwiGLU FFN (same shape as Step 12's `GatedSwiGLU`)
  - MoEFFN       : capacity-limited dispatch + load-balancing aux loss
  - MoEStats     : per-expert token counts, dropped tokens, aux loss

The implementation is deliberately a Python loop over experts (E is 4..8 in
this course). It is O(E · tokens) instead of a scatter kernel, but every number
(dispatch, capacity, drop, aux loss) is inspectable — which is the point.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class Router(nn.Module):
    """Token → expert assignment.

    ``probs`` are over *all* experts (used by the aux loss); ``weights`` are the
    top-k probabilities renormalised to sum to 1 (used to blend expert outputs).
    """

    def __init__(self, d_model: int, n_experts: int, top_k: int = 2) -> None:
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must satisfy 1 <= top_k <= n_experts")
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        # Auxiliary-loss-free balancing: bias is added to the *selection* score
        # only (never to the blend weights, never differentiated through).
        self.register_buffer("expert_bias", torch.zeros(n_experts))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (N, d) → weights (N, k), indices (N, k), probs (N, E)."""
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)
        select_scores = logits + self.expert_bias
        top_idx = select_scores.topk(self.top_k, dim=-1).indices
        weights = probs.gather(-1, top_idx)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return weights, top_idx, probs

    @torch.no_grad()
    def update_bias(self, counts: list[int], gamma: float) -> None:
        """Nudge under-used experts up and over-used experts down."""
        if gamma <= 0:
            return
        counts_t = torch.tensor(counts, dtype=self.expert_bias.dtype, device=self.expert_bias.device)
        mean = counts_t.mean()
        self.expert_bias += gamma * torch.sign(mean - counts_t)


def load_balance_loss(top_idx: torch.Tensor, probs: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Switch-Transformer aux loss: E · Σ f_i · P_i.

    ``f_i`` = fraction of *dispatch slots* going to expert i, ``P_i`` = mean gate
    probability for expert i. Uniform routing gives exactly 1.0; a collapse to a
    single expert gives ~E, so the gradient pushes both terms toward uniform.
    """
    slots = top_idx.numel()
    if slots == 0:
        return probs.new_zeros(())
    one_hot = F.one_hot(top_idx, n_experts).float()          # (N, k, E)
    f = one_hot.sum(dim=(0, 1)) / slots                      # (E,)
    p = probs.mean(dim=0)                                    # (E,)
    return n_experts * torch.sum(f * p)


# ---------------------------------------------------------------------------
# Expert
# ---------------------------------------------------------------------------
class Expert(nn.Module):
    """Gated SwiGLU FFN, identical maths to Step 12's dense FFN."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
@dataclass
class MoEStats:
    n_tokens: int = 0
    n_slots: int = 0
    expert_counts: list[int] = field(default_factory=list)
    dropped: int = 0
    capacity: int = 0
    aux_loss: float = 0.0
    entropy: float = 0.0

    @property
    def balance_ratio(self) -> float:
        """max / min dispatch count. Uniform routing → 1.0."""
        if not self.expert_counts:
            return float("nan")
        smallest = min(self.expert_counts)
        if smallest == 0:
            return float("inf")
        return max(self.expert_counts) / smallest

    @property
    def drop_rate(self) -> float:
        return self.dropped / self.n_slots if self.n_slots else 0.0

    def as_dict(self) -> dict:
        return {
            "n_tokens": self.n_tokens,
            "n_slots": self.n_slots,
            "expert_counts": list(self.expert_counts),
            "capacity": self.capacity,
            "dropped": self.dropped,
            "drop_rate": round(self.drop_rate, 4),
            "balance_ratio": round(self.balance_ratio, 4) if math.isfinite(self.balance_ratio) else self.balance_ratio,
            "aux_loss": round(self.aux_loss, 6),
            "entropy": round(self.entropy, 4),
        }


# ---------------------------------------------------------------------------
# MoE FFN
# ---------------------------------------------------------------------------
class MoEFFN(nn.Module):
    """Drop-in replacement for a block's dense FFN.

    Capacity per expert = ceil(capacity_factor · tokens · top_k / n_experts).
    Tokens beyond capacity are *dropped*: they keep the residual stream but get
    no expert contribution (GShard behaviour, with first-come-first-served
    admission instead of batch priority).
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        top_k: int = 2,
        expert_hidden: int | None = None,
        capacity_factor: float = 1.25,
        aux_weight: float = 0.01,
        expert_factory: Callable[[int, int], nn.Module] = Expert,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_hidden = expert_hidden or d_model
        self.capacity_factor = capacity_factor
        self.aux_weight = aux_weight

        self.router = Router(d_model, n_experts, top_k)
        self.experts = nn.ModuleList(
            [expert_factory(d_model, self.expert_hidden) for _ in range(n_experts)]
        )
        self.last_stats = MoEStats(expert_counts=[0] * n_experts)
        self.last_aux = torch.zeros(())
        self.last_probs: torch.Tensor | None = None

    # -- helpers -----------------------------------------------------------
    def capacity(self, n_tokens: int) -> int:
        slots = n_tokens * self.top_k
        return max(1, math.ceil(self.capacity_factor * slots / self.n_experts))

    def expert_params(self) -> int:
        return sum(p.numel() for expert in self.experts for p in expert.parameters())

    @torch.no_grad()
    def update_balance_bias(self, gamma: float) -> None:
        """Apply the auxiliary-loss-free rule using the last forward's counts."""
        if gamma > 0 and any(self.last_stats.expert_counts):
            self.router.update_bias(self.last_stats.expert_counts, gamma)

    # -- forward -----------------------------------------------------------
    def forward(self, x: torch.Tensor, collect_stats: bool = False) -> torch.Tensor:
        batch, seq, dim = x.shape
        flat = x.reshape(-1, dim)
        n_tokens = flat.size(0)

        weights, top_idx, probs = self.router(flat)
        aux = load_balance_loss(top_idx, probs, self.n_experts)
        entropy = float((-(probs * probs.clamp_min(1e-9).log()).sum(dim=-1).mean()).detach())

        capacity = self.capacity(n_tokens)
        out = flat.new_zeros(flat.shape)
        counts = [0] * self.n_experts
        dropped = 0

        for expert_id, expert in enumerate(self.experts):
            rows, slots = (top_idx == expert_id).nonzero(as_tuple=True)
            if rows.numel() > capacity:
                dropped += int(rows.numel()) - capacity
                rows, slots = rows[:capacity], slots[:capacity]
            if rows.numel() == 0:
                continue
            counts[expert_id] = int(rows.numel())
            expert_out = expert(flat[rows])
            out.index_add_(0, rows, expert_out * weights[rows, slots].unsqueeze(-1))

        self.last_aux = aux
        self.last_probs = probs.detach()
        self.last_stats = MoEStats(
            n_tokens=n_tokens,
            n_slots=n_tokens * self.top_k,
            expert_counts=counts,
            dropped=dropped,
            capacity=capacity,
            aux_loss=float(aux.detach()),
            entropy=entropy,
        )
        return out.view(batch, seq, dim)

    def extra_repr(self) -> str:  # pragma: no cover - debug aid
        return (f"experts={self.n_experts}, top_k={self.top_k}, "
                f"hidden={self.expert_hidden}, capacity={self.capacity_factor}")


class MoEBlock(nn.Module):
    """Pre-norm decoder block whose FFN is a mixture of experts."""

    def __init__(self, attn: nn.Module, norm1: nn.Module, norm2: nn.Module,
                 d_model: int, **moe_kwargs) -> None:
        super().__init__()
        self.norm1 = norm1
        self.attn = attn
        self.norm2 = norm2
        self.ff = MoEFFN(d_model, **moe_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))
