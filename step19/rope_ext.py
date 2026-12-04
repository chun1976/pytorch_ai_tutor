#!/usr/bin/env python3
"""Step 19: RoPE context extension from scratch.

Four variants, one code path (``build_tables``) so the only difference is the
per-dimension frequency scale:

  raw   θ_i' = θ_i                                  (no extension)
  PI    θ_i' = θ_i / s                              (linear position interpolation)
  NTK   base' = base · s^(d/(d-2))                  (NTK-aware frequency scaling)
  YaRN  per-dim blend + attention temperature        (simplified; see docs)

The tables are installed into a Step 12 model by rebuilding the ``rope_cos`` /
``rope_sin`` buffers. ``step12/model.py`` is not modified.
"""
from __future__ import annotations

import math
from typing import Literal

import torch

Method = Literal["raw", "pi", "ntk", "yarn"]


def inv_freqs(head_dim: int, base: float = 10000.0) -> torch.Tensor:
    """θ_i = base^(-2i/d) for i in [0, d/2)."""
    return 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))


def scaled_inv_freqs(
    head_dim: int,
    method: Method,
    factor: float,
    base: float = 10000.0,
    trained_len: int = 512,
) -> torch.Tensor:
    """Per-dimension frequencies after the extension method is applied."""
    theta = inv_freqs(head_dim, base)
    if method == "raw":
        return theta
    if factor <= 1.0:
        raise ValueError("factor must be > 1 for an extension method")

    if method == "pi":
        return theta / factor

    if method == "ntk":
        base_prime = base * factor ** (head_dim / (head_dim - 2))
        return inv_freqs(head_dim, base_prime)

    if method == "yarn":
        # Simplified YaRN: dimensions whose wavelength already fits the trained
        # window keep raw frequencies; dimensions beyond s·trained_len are fully
        # interpolated; the band in between is linearly blended (in log λ).
        wavelengths = 2 * math.pi / theta                        # (d/2,)
        low = float(trained_len)
        high = float(trained_len) * factor
        scale = torch.ones_like(theta)
        for index, wavelength in enumerate(wavelengths.tolist()):
            if wavelength <= low:
                scale[index] = 1.0
            elif wavelength >= high:
                scale[index] = 1.0 / factor
            else:
                gamma = (math.log(wavelength) - math.log(low)) / (math.log(high) - math.log(low))
                scale[index] = (1 - gamma) * 1.0 + gamma * (1.0 / factor)
        return theta * scale

    raise ValueError(f"unknown method: {method}")


def yarn_temperature(factor: float) -> float:
    """YaRN attention temperature: logits are divided by this value."""
    return 0.1 * math.log(factor) + 1.0


def build_tables(
    head_dim: int,
    max_positions: int,
    method: Method = "raw",
    factor: float = 1.0,
    base: float = 10000.0,
    trained_len: int = 512,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) shaped (1, 1, max_positions, head_dim), Step 12 layout."""
    theta = scaled_inv_freqs(head_dim, method, factor, base, trained_len)
    positions = torch.arange(max_positions).float()
    angles = torch.outer(positions, theta)              # (P, d/2)
    emb = torch.cat([angles, angles], dim=-1)           # (P, d)
    if method == "yarn" and factor > 1.0:
        # Dividing logits by T == scaling q and k by T^-0.5 each.
        gain = yarn_temperature(factor) ** -0.5
        cos, sin = emb.cos() * gain, emb.sin() * gain
    else:
        cos, sin = emb.cos(), emb.sin()
    return (cos.unsqueeze(0).unsqueeze(0).to(dtype),
            sin.unsqueeze(0).unsqueeze(0).to(dtype))


@torch.no_grad()
def extend_rope(model, method: Method, factor: float, max_positions: int,
                trained_len: int = 512, base: float = 10000.0) -> dict:
    """Install new RoPE tables into every attention block. Returns a summary."""
    patched = 0
    for block in getattr(model, "blocks", []):
        attn = getattr(block, "attn", None)
        if attn is None or not hasattr(attn, "rope_cos"):
            continue
        cos, sin = build_tables(attn.head_dim, max_positions, method, factor,
                                base, trained_len,
                                dtype=attn.rope_cos.dtype)
        attn.rope_cos = cos.to(attn.rope_cos.device)
        attn.rope_sin = sin.to(attn.rope_sin.device)
        patched += 1
    if patched == 0:
        raise RuntimeError("no RoPE buffers found on this model")
    return {"patched_layers": patched, "method": method, "factor": factor,
            "max_positions": max_positions, "trained_len": trained_len}
