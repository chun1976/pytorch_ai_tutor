#!/usr/bin/env python3
"""Tests for step11/export.py — LoRA folding / merged export."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import torch

_step11_dir = pathlib.Path(__file__).parent.parent / "step11"
_spec = importlib.util.spec_from_file_location(
    "step11.export", _step11_dir / "export.py"
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
sys.modules["step11.export"] = _mod
_spec.loader.exec_module(_mod)

DecoderOnlyLM = _mod.DecoderOnlyLM
DecoderOnlyLMConfig = _mod.DecoderOnlyLMConfig


def _make_lora_model() -> DecoderOnlyLM:
    cfg = DecoderOnlyLMConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        vocab_size=64,
        max_seq_len=32,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        dropout=0.0,
        apply_lora=True,
    )
    model = DecoderOnlyLM(cfg)
    model.eval()

    # LoRA 的 B 矩阵默认是零，这里随机化才能检验折叠是否真的生效
    torch.manual_seed(0)
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.1)
    return model


class TestFoldLora:
    def test_fold_preserves_logits(self) -> None:
        model = _make_lora_model()
        probe = torch.randint(0, 64, (2, 16))

        with torch.no_grad():
            before = model(probe)["logits"].clone()
            _mod.fold_lora(model)
            after = model(probe)["logits"]

        assert torch.allclose(before, after, atol=1e-5), (
            (before - after).abs().max().item()
        )

    def test_fold_removes_lora_and_disables_flag(self) -> None:
        model = _make_lora_model()
        _mod.fold_lora(model)

        names = [n for n, _ in model.named_parameters()]
        assert not any("lora" in n for n in names)
        for block in model.blocks:
            assert block.attn.apply_lora is False
            assert hasattr(block.attn, "W_q")
            assert not hasattr(block.attn, "lora_Q")

    def test_fold_reduces_param_count(self) -> None:
        model = _make_lora_model()
        before = model.param_count()
        _mod.fold_lora(model)
        after = model.param_count()
        assert after < before

    def test_fold_is_idempotent(self) -> None:
        model = _make_lora_model()
        probe = torch.randint(0, 64, (2, 8))
        _mod.fold_lora(model)
        with torch.no_grad():
            first = model(probe)["logits"].clone()
            _mod.fold_lora(model)  # 第二次应直接跳过
            second = model(probe)["logits"]
        assert torch.allclose(first, second, atol=1e-6)


class TestHelpers:
    def test_infer_max_seq_len(self) -> None:
        model = _make_lora_model()
        sd = model.state_dict()
        assert _mod.infer_max_seq_len(sd) == 32

    def test_infer_max_seq_len_default(self) -> None:
        assert _mod.infer_max_seq_len({}) == 512
