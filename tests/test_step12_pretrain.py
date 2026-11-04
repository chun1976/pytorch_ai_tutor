#!/usr/bin/env python3
"""Tests for step12 — GPT pretraining model, training loop, and utilities."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
import sys
import tempfile
from dataclasses import asdict

import pytest
import torch

# ── Import step12 modules via importlib ──────────────────────────────
_STEP12 = pathlib.Path(__file__).parent.parent / "step12"
sys.path.insert(0, str(_STEP12))

_model_path = _STEP12 / "model.py"
_spec = importlib.util.spec_from_file_location("model", _model_path)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["model"] = _mod
_spec.loader.exec_module(_mod)

_train_path = _STEP12 / "train_pretrain.py"
_spec_train = importlib.util.spec_from_file_location("train_pretrain", _train_path)
_mod_train = importlib.util.module_from_spec(_spec_train)
sys.modules["train_pretrain"] = _mod_train
_spec_train.loader.exec_module(_mod_train)

GPT = _mod.GPT
GPTConfig = _mod.GPTConfig
RMSNorm = _mod.RMSNorm
GatedSwiGLU = _mod.GatedSwiGLU
CausalSelfAttention = _mod.CausalSelfAttention
DecoderBlock = _mod.DecoderBlock
compute_z_loss = _mod_train.compute_z_loss
PackedDataset = _mod_train.PackedDataset
WarmupCosineScheduler = _mod_train.WarmupCosineScheduler
half_lr_and_reload = _mod_train.half_lr_and_reload


# ================================================================
# 1. GPTConfig assertions
# ================================================================
class TestGPTConfig:
    def test_default_values(self) -> None:
        c = GPTConfig()
        assert c.d_model == 256
        assert c.n_heads == 8
        assert c.n_layers == 4
        assert c.vocab_size == 4096
        assert c.max_seq_len == 512
        assert c.n_kv_heads == 8
        # ffn_hidden is auto-computed in __post_init__
        assert c.ffn_hidden == round(8 * 256 / 3 / 64) * 64
        assert c.dropout == 0.0
        assert c.tie_weights is True
        assert c.norm_type == "rmsnorm"

    def test_auto_ffn_hidden(self) -> None:
        c = GPTConfig(d_model=256)
        assert c.ffn_hidden == round(8 * 256 / 3 / 64) * 64

    def test_gqa_divisibility(self) -> None:
        GPTConfig(d_model=64, n_heads=8, n_kv_heads=4)   # OK
        GPTConfig(d_model=96, n_heads=12, n_kv_heads=4)  # OK
        with pytest.raises(AssertionError):
            GPTConfig(d_model=64, n_heads=8, n_kv_heads=3)  # 3 does not divide 8

    def test_default_kv_heads_follows_heads(self) -> None:
        """不显式指定时，GQA 退化为 MHA（n_kv_heads == n_heads）。"""
        c = GPTConfig(d_model=64, n_heads=4, n_layers=1, vocab_size=100)
        assert c.n_kv_heads == 4

    def test_all_presets_build(self) -> None:
        """tiny/small/base 三个 preset 都必须能构建（回归：曾因 12%8 崩溃）。"""
        for name in ("tiny", "small", "base"):
            cfg = _mod_train.get_preset(name, vocab_size=1024)
            assert cfg.n_heads % cfg.n_kv_heads == 0
            model = GPT(cfg)
            assert model.param_count() > 0

    def test_d_model_divisible_by_heads(self) -> None:
        with pytest.raises(AssertionError):
            GPTConfig(d_model=100, n_heads=8)


# ================================================================
# 2. RMSNorm
# ================================================================
class TestRMSNorm:
    def test_shape(self) -> None:
        m = RMSNorm(64)
        x = torch.randn(2, 8, 64)
        y = m(x)
        assert y.shape == (2, 8, 64)

    def test_scale_is_learnable(self) -> None:
        m = RMSNorm(32)
        assert isinstance(m.scale, torch.nn.Parameter)
        assert m.scale.shape == (32,)

    def test_init_ones(self) -> None:
        m = RMSNorm(32)
        assert torch.allclose(m.scale, torch.ones(32))

    def test_output_differs_from_input(self) -> None:
        m = RMSNorm(16)
        x = torch.ones(1, 4, 16) * 2.0
        y = m(x)
        # scale is 1s but rms normalization still changes values
        assert not torch.allclose(y, x)


# ================================================================
# 3. GQA: KV expansion and n_kv_heads < n_heads
# ================================================================
class TestGQA:
    def test_kv_heads_smaller(self) -> None:
        """GQA: n_kv_heads=4, n_heads=8 → repeat_kvs=2."""
        config = GPTConfig(d_model=64, n_heads=8, n_kv_heads=4, max_seq_len=32)
        attn = CausalSelfAttention(config)
        assert attn.repeat_kvs == 2
        # K/V projection output dim should be n_kv_heads * head_dim
        assert attn.W_k.out_features == 4 * 8  # 32
        assert attn.W_v.out_features == 32
        # Q projection output dim = n_heads * head_dim = 64
        assert attn.W_q.out_features == 64

    def test_kv_expansion_shape(self) -> None:
        config = GPTConfig(d_model=64, n_heads=8, n_kv_heads=4, max_seq_len=16)
        attn = CausalSelfAttention(config)
        x = torch.randn(2, 8, 64)
        out = attn(x)
        assert out.shape == (2, 8, 64)

    def test_mha_fallback(self) -> None:
        """When n_kv_heads == n_heads, behaviour matches MHA."""
        config = GPTConfig(d_model=64, n_heads=4, n_kv_heads=4, max_seq_len=16)
        attn = CausalSelfAttention(config)
        assert attn.repeat_kvs == 1
        x = torch.randn(1, 4, 64)
        out = attn(x)
        assert out.shape == (1, 4, 64)


# ================================================================
# 4. GatedSwiGLU shape
# ================================================================
class TestGatedSwiGLU:
    def test_shape(self) -> None:
        ffn = GatedSwiGLU(d_model=32, d_ff=128)
        x = torch.randn(2, 4, 32)
        y = ffn(x)
        assert y.shape == (2, 4, 32)

    def test_ff_hidden_auto(self) -> None:
        config = GPTConfig(d_model=256)
        assert config.ffn_hidden == round(8 * 256 / 3 / 64) * 64


# ================================================================
# 5. GPT forward: shape, finite loss, label shift, ignore_index
# ================================================================
class TestGPTForward:
    def _make_model(self, **kwargs) -> GPT:
        defaults = dict(d_model=64, n_heads=4, n_layers=2, vocab_size=128,
                        max_seq_len=32, n_kv_heads=4)
        defaults.update(kwargs)
        return GPT(GPTConfig(**defaults))

    def test_forward_shape(self) -> None:
        model = self._make_model()
        ids = torch.randint(0, 128, (2, 16))
        out = model(ids)
        assert out["logits"].shape == (2, 16, 128)
        assert out["loss"] is None

    def test_forward_with_labels(self) -> None:
        model = self._make_model()
        ids = torch.randint(0, 128, (2, 16))
        out = model(ids, labels=ids)
        assert out["loss"] is not None
        assert torch.isfinite(out["loss"])

    def test_loss_is_finite(self) -> None:
        model = self._make_model()
        ids = torch.randint(0, 128, (1, 8))
        out = model(ids, labels=ids)
        assert torch.isfinite(out["loss"]).item()
        assert out["loss"].item() > 0

    def test_label_shift_correctness(self) -> None:
        """Verify logits[:, :-1] vs labels[:, 1:] matches manual CE."""
        model = self._make_model(vocab_size=16, d_model=32, n_heads=2, n_layers=1, n_kv_heads=2)
        ids = torch.randint(0, 16, (1, 8))
        out = model(ids, labels=ids)
        loss = out["loss"]

        # Manual CE on the same shifted tensors
        logits = out["logits"]
        logits_shift = logits[:, :-1, :].reshape(-1, logits.size(-1))
        labels_shift = ids[:, 1:].reshape(-1)
        manual_loss = torch.nn.functional.cross_entropy(logits_shift, labels_shift)
        assert torch.isclose(loss, manual_loss, atol=1e-6), \
            f"Model loss {loss.item():.6f} != manual {manual_loss.item():.6f}"

    def test_ignore_index(self) -> None:
        model = self._make_model(vocab_size=8)
        ids = torch.randint(0, 8, (1, 8))
        labels = ids.clone()
        labels[0, 2:5] = -100  # ignore these positions
        out = model(ids, labels=labels)
        assert torch.isfinite(out["loss"])

    def test_weight_tying(self) -> None:
        model = self._make_model(tie_weights=True)
        assert model.lm_head.weight is model.embed.weight

    def test_weight_not_tied_when_disabled(self) -> None:
        model = self._make_model(tie_weights=False)
        assert model.lm_head.weight is not model.embed.weight


# ================================================================
# 6. generate: length, shape, greedy determinism
# ================================================================
class TestGenerate:
    def test_generate_length(self) -> None:
        model = GPT(GPTConfig(d_model=32, n_heads=2, n_layers=1,
                               vocab_size=64, max_seq_len=16, n_kv_heads=2))
        prompt = torch.randint(0, 64, (1, 4))
        out = model.generate(prompt, max_new_tokens=8, temperature=0.0)
        assert out.shape == (1, 4 + 8)

    def test_greedy_deterministic(self) -> None:
        model = GPT(GPTConfig(d_model=32, n_heads=2, n_layers=1,
                               vocab_size=64, max_seq_len=16, n_kv_heads=2))
        prompt = torch.tensor([[1, 2]])
        out1 = model.generate(prompt, max_new_tokens=5, temperature=0.0)
        out2 = model.generate(prompt, max_new_tokens=5, temperature=0.0)
        assert torch.equal(out1, out2)

    def test_temperature_sampling(self) -> None:
        model = GPT(GPTConfig(d_model=32, n_heads=2, n_layers=1,
                               vocab_size=64, max_seq_len=16, n_kv_heads=2))
        prompt = torch.tensor([[1, 2]])
        # With high temperature, should still produce valid output
        out = model.generate(prompt, max_new_tokens=4, temperature=2.0)
        assert out.shape == (1, 6)


# ================================================================
# 7. PackedDataset
# ================================================================
class TestPackedDataset:
    def _make_tok(self) -> object:
        """Minimal tokenizer mock."""
        class Tok:
            def encode(self, text: str) -> list[int]:
                return [ord(c) % 100 for c in text if c.isalnum()]
            def decode(self, ids: list[int]) -> str:
                return "".join(chr(i % 127) for i in ids)
            @property
            def vocab_size(self):
                return 100
        return Tok()

    def test_chunk_count(self) -> None:
        texts = ["hello world foo bar baz"] * 10
        ds = PackedDataset(texts, self._make_tok(), seq_len=8)
        assert len(ds) > 0
        # Just verify all chunks are exactly seq_len
        for i in range(len(ds)):
            assert ds[i][0].shape[0] == 8

    def test_token_conservation(self) -> None:
        texts = ["abc def ghi jkl mno pqr stu vwx yz"]
        ds = PackedDataset(texts, self._make_tok(), seq_len=10)
        assert len(ds) > 0
        total = sum(ds[i][0].shape[0] for i in range(len(ds)))
        assert total == len(ds) * 10  # all chunks are exact seq_len

    def test_labels_equal_input(self) -> None:
        texts = ["the quick brown fox"]
        ds = PackedDataset(texts, self._make_tok(), seq_len=16)
        inp, lab = ds[0]
        assert torch.equal(inp, lab)


# ================================================================
# 8. Checkpoint save/resume
# ================================================================
class TestCheckpoint:
    def test_save_resume_restores_step_and_loss(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            # Build a tiny model
            config = GPTConfig(d_model=32, n_heads=2, n_layers=1,
                               vocab_size=64, max_seq_len=16, n_kv_heads=2)
            model = GPT(config)
            ids = torch.randint(0, 64, (1, 8))
            out = model(ids, labels=ids)
            loss_before = out["loss"].item()

            # Save
            ckpt = {
                "model": model.state_dict(),
                "optimizer": {},
                "step": 42,
                "best_val_loss": 1.5,
                "ema_loss": 2.0,
                "rollback_count": 0,
                "last_lr": 3e-4,
                "config": asdict(config),
                "training_start": 0.0,
            }
            path = pathlib.Path(tmpdir) / "ckpt.pt"
            torch.save(ckpt, path)

            # Load
            loaded = torch.load(path, map_location="cpu", weights_only=False)
            model2 = GPT(GPTConfig(**loaded["config"]))
            model2.load_state_dict(loaded["model"])
            assert loaded["step"] == 42
            assert loaded["best_val_loss"] == 1.5

            # Forward pass on loaded model should give same loss
            out2 = model2(ids, labels=ids)
            assert torch.isclose(out2["loss"], out["loss"], atol=1e-6)


# ================================================================
# 9. z-loss
# ================================================================
class TestZLoss:
    def test_finite_and_non_negative(self) -> None:
        logits = torch.randn(2, 4, 16)
        loss = compute_z_loss(logits, weight=1e-4)
        assert torch.isfinite(loss)
        assert loss.item() >= 0

    def test_zero_logits(self) -> None:
        logits = torch.zeros(1, 4, 8)
        loss = compute_z_loss(logits, weight=1e-4)
        # logsumexp(0) = log(8), loss = 1e-4 * (log(8))^2
        expected = 1e-4 * (math.log(8) ** 2)
        assert torch.isclose(loss, torch.tensor(expected), atol=1e-8)


# ================================================================
# 10. LR scheduler & spike rollback
# ================================================================================================================
class TestLRScheduler:
    def test_warmup_increases_lr(self) -> None:
        model = GPT(GPTConfig(d_model=32, n_heads=2, n_layers=1,
                               vocab_size=64, max_seq_len=16, n_kv_heads=2))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        sched = WarmupCosineScheduler(opt, peak_lr=1.0, total_steps=100)
        # Initial LR from optimizer
        lr_0 = opt.param_groups[0]["lr"]
        sched.step(0)
        lr_1 = opt.param_groups[0]["lr"]
        sched.step(4)
        lr_5 = opt.param_groups[0]["lr"]
        # Within warmup: LR should increase from step 0 to step 4
        assert lr_1 < lr_5  # warmup increases

    def test_cosine_decay(self) -> None:
        model = GPT(GPTConfig(d_model=32, n_heads=2, n_layers=1,
                               vocab_size=64, max_seq_len=16, n_kv_heads=2))
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        sched = WarmupCosineScheduler(opt, peak_lr=1.0, total_steps=100)
        # Jump past warmup
        for _ in range(10):
            sched.step(_)
        lr_start = opt.param_groups[0]["lr"]
        # Cosine decay to near-min
        for i in range(80):
            sched.step(10 + i)
        lr_end = opt.param_groups[0]["lr"]
        assert lr_end < lr_start  # cosine decayed


class TestSpikeRollback:
    def test_halves_lr(self) -> None:
        import tempfile
        config = GPTConfig(d_model=32, n_heads=2, n_layers=1,
                           vocab_size=64, max_seq_len=16, n_kv_heads=2)
        model = GPT(config)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        # Save a checkpoint first
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "step": 0, "best_val_loss": 0.0, "ema_loss": 0.0,
                     "rollback_count": 0, "last_lr": 1e-3,
                     "config": asdict(config), "training_start": 0.0}, ckpt_path)

        sched = WarmupCosineScheduler(opt, peak_lr=1e-3, total_steps=100)
        model2, opt2, sched2, rc, new_lr, msg = half_lr_and_reload(
            model, opt, sched, pathlib.Path(ckpt_path), 1e-3, 0
        )
        assert rc == 1
        assert new_lr == 5e-4
        assert "SPIKE ROLLBACK" in msg
        os.unlink(ckpt_path)

    def test_max_rollback_stops(self) -> None:
        import tempfile
        config = GPTConfig(d_model=32, n_heads=2, n_layers=1,
                           vocab_size=64, max_seq_len=16, n_kv_heads=2)
        model = GPT(config)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "step": 0, "best_val_loss": 0.0, "ema_loss": 0.0,
                     "rollback_count": 0, "last_lr": 1e-3,
                     "config": asdict(config), "training_start": 0.0}, ckpt_path)

        sched = WarmupCosineScheduler(opt, peak_lr=1e-3, total_steps=100)
        # Already at max rollback
        _, _, _, rc, _, msg = half_lr_and_reload(
            model, opt, sched, pathlib.Path(ckpt_path), 1e-3, 2, max_rollback=2
        )
        assert rc == 2
        assert msg == ""
        os.unlink(ckpt_path)


# ================================================================
# 11. Model param counts per preset
# ================================================================
class TestPresets:
    def test_tiny_params(self) -> None:
        config = GPTConfig(d_model=256, n_heads=8, n_layers=4,
                           vocab_size=1024, max_seq_len=512, n_kv_heads=8)
        model = GPT(config)
        # ~3.5M params expected
        assert 3_000_000 < model.param_count() < 5_000_000

    def test_small_params(self) -> None:
        config = GPTConfig(d_model=384, n_heads=12, n_layers=6,
                           vocab_size=1024, max_seq_len=512, n_kv_heads=12)
        model = GPT(config)
        assert 10_000_000 < model.param_count() < 25_000_000

    def test_base_params(self) -> None:
        config = GPTConfig(d_model=512, n_heads=16, n_layers=8,
                           vocab_size=1024, max_seq_len=512, n_kv_heads=16)
        model = GPT(config)
        assert 20_000_000 < model.param_count() < 45_000_000

    def test_num_parameters_non_embedding(self) -> None:
        config = GPTConfig(d_model=64, n_heads=4, n_layers=2,
                           vocab_size=128, max_seq_len=32, n_kv_heads=4)
        model = GPT(config)
        total = model.param_count()
        without_embed = model.num_parameters(non_embedding=True)
        assert without_embed < total


# ================================================================
# 12. Norm type: layernorm vs rmsnorm
# ================================================================
class TestNormTypes:
    def test_layernorm_runs(self) -> None:
        config = GPTConfig(d_model=64, n_heads=4, n_layers=2,
                           vocab_size=128, max_seq_len=32, n_kv_heads=4,
                           norm_type="layernorm")
        model = GPT(config)
        ids = torch.randint(0, 128, (1, 16))
        out = model(ids, labels=ids)
        assert torch.isfinite(out["loss"])

    def test_rmsnorm_runs(self) -> None:
        config = GPTConfig(d_model=64, n_heads=4, n_layers=2,
                           vocab_size=128, max_seq_len=32, n_kv_heads=4,
                           norm_type="rmsnorm")
        model = GPT(config)
        ids = torch.randint(0, 128, (1, 16))
        out = model(ids, labels=ids)
        assert torch.isfinite(out["loss"])
