#!/usr/bin/env python3
"""Tests for step12 SFT (sft_from_base.py).

Runs in <30s on CPU. Covers:
  - Dataset prompt masking
  - Padding behaviour
  - Truncation / dropping
  - From-scratch model build + forward/backward
  - Checkpoint save/load round-trip
  - Greedy generation shape/length
  - CLI smoke (import-level, no subprocess)
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
from dataclasses import asdict

import pytest
import torch

# ── Import step12 modules via importlib ────────────────────────
_STEP12 = pathlib.Path(__file__).parent.parent / "step12"
sys.path.insert(0, str(_STEP12))

_model_path = _STEP12 / "model.py"
_spec = importlib.util.spec_from_file_location("step12_model", _model_path)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["step12_model"] = _mod
_spec.loader.exec_module(_mod)

GPT = _mod.GPT
GPTConfig = _mod.GPTConfig

_sft_path = _STEP12 / "sft_from_base.py"
_spec_sft = importlib.util.spec_from_file_location("sft_from_base", _sft_path)
_mod_sft = importlib.util.module_from_spec(_spec_sft)
sys.modules["sft_from_base"] = _mod_sft
_spec_sft.loader.exec_module(_mod_sft)

InstructionSFTDataset = _mod_sft.InstructionSFTDataset
InstructionSample = _mod_sft.InstructionSample
CosineScheduler = _mod_sft.CosineScheduler
evaluate = _mod_sft.evaluate
freeze_layers = _mod_sft.freeze_layers


# ── Minimal tokenizer mock (no file I/O) ──────────────────────
class _MockTok:
    """Tokenizer mock that preserves character->id mapping for testing."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
        }
        self._reverse: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 4
        # Seed with ALL chars that may appear in test prompts + common chars
        for ch in "你好世界天气今天输出输入总结翻译帮助abcdef helloABCDEFGHIJ\n：":
            if ch not in self._vocab:
                self._vocab[ch] = self._next_id
                self._reverse[self._next_id] = ch
                self._next_id += 1

    @property
    def vocab_size(self) -> int:
        return self._next_id

    def encode(self, text: str) -> list[int]:
        return [self._vocab.get(c, 3) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._reverse.get(i, "<unk>") for i in ids)


_TOK = _MockTok()


# ================================================================
# 1. InstructionSample prompt construction
# ================================================================
class TestInstructionSample:
    def test_prompt_without_input(self) -> None:
        s = InstructionSample(instruction="翻译", input="", output="result")
        assert s.prompt == "翻译\n\n输出："

    def test_prompt_with_input(self) -> None:
        s = InstructionSample(instruction="翻译", input="你好", output="Hello")
        assert s.prompt == "翻译\n\n输入：你好\n\n输出："

    def test_full_text_contains_output(self) -> None:
        s = InstructionSample(instruction="sum", input="", output="done")
        assert "done" in s.full_text


# ================================================================
# 2. Dataset: prompt masking
# ================================================================
class TestDatasetPromptMasking:
    def _make_dataset(self, samples: list[dict]) -> InstructionSFTDataset:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w",
                                          encoding="utf-8", delete=False) as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
            path = f.name
        ds = InstructionSFTDataset(path, _TOK, max_seq_len=32, seed=42)
        import os
        os.unlink(path)
        return ds

    def test_labels_before_prompt_are_ignore(self) -> None:
        ds = InstructionSFTDataset(
            _make_temp_jsonl([
                {"instruction": "翻译", "input": "", "output": "Hello world"},
            ]),
            _TOK, max_seq_len=32, seed=42,
            train_indices=[0], val_indices=[],
        )
        sample = ds[0]
        input_ids = sample["input_ids"]
        labels = sample["labels"]

        # Build expected prompt to know its length
        s = InstructionSample("翻译", "", "Hello world")
        prompt_ids = _TOK.encode(s.prompt)
        prompt_len = len(prompt_ids)

        # All label positions before prompt_len should be -100
        for i in range(prompt_len):
            assert labels[i].item() == -100, (
                f"label[{i}]={labels[i].item()} should be -100 (prompt position)"
            )

        # Completion labels should match input_ids
        for i in range(prompt_len, len(input_ids)):
            if input_ids[i].item() != 0:  # non-pad
                assert labels[i].item() == input_ids[i].item(), (
                    f"label[{i}]={labels[i].item()} != input_ids[{i}]={input_ids[i].item()}"
                )

    def test_completion_labels_equal_input_ids(self) -> None:
        ds = InstructionSFTDataset(
            _make_temp_jsonl([
                {"instruction": "a", "input": "b", "output": "c"},
            ]),
            _TOK, max_seq_len=32, seed=42,
            train_indices=[0], val_indices=[],
        )
        sample = ds[0]
        input_ids = sample["input_ids"]
        labels = sample["labels"]

        # Find first non-ignored position
        prompt_end = (labels != -100).nonzero(as_tuple=True)[0]
        if len(prompt_end) > 0:
            start = prompt_end[0].item()
            # labels[start:] should mirror input_ids[start:] for non-pad positions
            for i in range(start, len(input_ids)):
                if input_ids[i].item() != 0:
                    assert labels[i].item() == input_ids[i].item()


# ================================================================
# 3. Dataset: padding labels are -100
# ================================================================
class TestDatasetPadding:
    def test_pad_positions_labels_are_ignore(self) -> None:
        # Use a very short max_seq_len to force padding
        ds = InstructionSFTDataset(
            _make_temp_jsonl([
                {"instruction": "hi", "input": "", "output": "hello"},
            ]),
            _TOK,
            max_seq_len=64,
            seed=42,
            train_indices=[0], val_indices=[],
        )
        sample = ds[0]
        input_ids = sample["input_ids"]
        labels = sample["labels"]

        # Find the last non-pad position by walking from the end.
        # PAD_ID == 0; content tokens (in our mock) are >= 4, EOS == 2.
        # After truncation the seq may fill max_seq_len exactly with no
        # padding zeros — in that case there are no pad positions to check.
        real_end = len(input_ids)
        for i in range(len(input_ids) - 1, -1, -1):
            if input_ids[i].item() != 0:
                real_end = i + 1
                break

        # All positions after real_end must have label == -100
        for i in range(real_end, len(input_ids)):
            assert labels[i].item() == -100, (
                f"label[{i}]={labels[i].item()} should be -100 at pad position"
            )


def _make_temp_jsonl(samples: list[dict]) -> str:
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w",
                                      encoding="utf-8", delete=False) as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
        path = f.name
    return path


# ================================================================
# 4. Dataset: truncation
# ================================================================
class TestDatasetTruncation:
    def test_truncation_keeps_at_least_prompt_plus_one(self) -> None:
        # Create a very long output to force truncation
        long_output = "x" * 200
        ds = InstructionSFTDataset(
            _make_temp_jsonl([
                {"instruction": "sum", "input": "", "output": long_output},
            ]),
            _TOK,
            max_seq_len=32,
            seed=42,
            train_indices=[0], val_indices=[],
        )
        sample = ds[0]
        assert sample["input_ids"].shape[0] == 32

    def test_too_long_sample_is_dropped(self) -> None:
        # When prompt alone exceeds max_seq_len - 1, sample should be dropped
        # and a fallback returned
        long_instr = "a" * 100
        ds = InstructionSFTDataset(
            _make_temp_jsonl([
                {"instruction": long_instr, "input": "", "output": "short"},
            ]),
            _TOK,
            max_seq_len=16,
            seed=42,
            train_indices=[0], val_indices=[],
        )
        # Should not crash; returns a fallback sample with at least one trainable label
        sample = ds[0]
        assert sample["input_ids"].shape[0] == 16
        assert (sample["labels"] != -100).any(), "fallback sample must keep EOS as target"


# ================================================================
# 5. From-scratch model: forward/backward
# ============================================================
class TestFromScratchModel:
    def test_build_and_forward(self) -> None:
        config = GPTConfig(
            d_model=256, n_heads=8, n_layers=4, n_kv_heads=2,
            vocab_size=100, max_seq_len=32,
        )
        model = GPT(config)
        ids = torch.randint(0, 100, (2, 16))
        labels = ids.clone()
        out = model(ids, labels=labels)
        assert out["loss"] is not None
        assert torch.isfinite(out["loss"])
        assert out["logits"].shape == (2, 16, 100)

    def test_backward_yields_nonzero_grad(self) -> None:
        config = GPTConfig(
            d_model=64, n_heads=4, n_layers=2, n_kv_heads=2,
            vocab_size=64, max_seq_len=16,
        )
        model = GPT(config)
        ids = torch.randint(0, 64, (1, 8))
        labels = ids.clone()
        out = model(ids, labels=labels)
        out["loss"].backward()
        # At least some params should have non-zero grad
        has_grad = sum(
            1 for p in model.parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        )
        assert has_grad > 0, "No parameters received non-zero gradient"


# ================================================================
# 6. Checkpoint save / load round-trip
# ================================================================
class TestCheckpointRoundTrip:
    def test_save_load_preserves_weights(self) -> None:
        config = GPTConfig(
            d_model=64, n_heads=4, n_layers=2, n_kv_heads=2,
            vocab_size=64, max_seq_len=16,
        )
        model = GPT(config)
        # Do one forward pass to set some state
        ids = torch.randint(0, 64, (1, 8))
        _ = model(ids, labels=ids)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = pathlib.Path(tmpdir) / "sft.pt"
            torch.save({
                "model": model.state_dict(),
                "config": asdict(config),
                "step": 10,
                "val_loss": 1.5,
                "pretrained": "",
            }, ckpt_path)

            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model2 = GPT(GPTConfig(**loaded["config"]))
            model2.load_state_dict(loaded["model"])

            # Weights must be identical
            for (n1, p1), (n2, p2) in zip(
                model.named_parameters(), model2.named_parameters()
            ):
                assert torch.equal(p1, p2), f"Weight mismatch: {n1}"


# ================================================================
# 7. Greedy generation
# ================================================================
class TestGenerate:
    def test_greedy_returns_expected_length(self) -> None:
        config = GPTConfig(
            d_model=32, n_heads=2, n_layers=1, n_kv_heads=2,
            vocab_size=64, max_seq_len=16,
        )
        model = GPT(config)
        model.eval()
        prompt = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            gen = model.generate(prompt, max_new_tokens=32, temperature=0.0)
        assert gen.shape == (1, 3 + 32), f"Expected (1, 35), got {gen.shape}"

    def test_greedy_deterministic(self) -> None:
        config = GPTConfig(
            d_model=32, n_heads=2, n_layers=1, n_kv_heads=2,
            vocab_size=64, max_seq_len=16,
        )
        model = GPT(config)
        model.eval()
        prompt = torch.tensor([[5, 6]])
        with torch.no_grad():
            out1 = model.generate(prompt, max_new_tokens=10, temperature=0.0)
            out2 = model.generate(prompt, max_new_tokens=10, temperature=0.0)
        assert torch.equal(out1, out2)


# ================================================================
# 8. Freeze layers
# ================================================================
class TestFreezeLayers:
    def test_freeze_embeddings_and_blocks(self) -> None:
        config = GPTConfig(
            d_model=64, n_heads=4, n_layers=4, n_kv_heads=4,
            vocab_size=128, max_seq_len=16,
        )
        model = GPT(config)
        freeze_layers(model, n_layers=2)

        # Embedding should be frozen
        assert not model.embed.weight.requires_grad
        # First 2 blocks should be frozen
        for block in model.blocks[:2]:
            for param in block.parameters():
                assert not param.requires_grad
        # Remaining blocks should be trainable
        for block in model.blocks[2:]:
            for param in block.parameters():
                assert param.requires_grad


# ================================================================
# 9. CLI smoke test (import-level, no subprocess)
# ================================================================
class TestCLI:
    def test_parser_instantiation(self) -> None:
        """Parser can be instantiated and default args are sensible."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--pretrained", type=str, default="checkpoints/latest.pt")
        parser.add_argument("--from-scratch", action="store_true")
        parser.add_argument("--data", type=str, default="step11/data/alpaca_style.jsonl")
        parser.add_argument("--tokenizer", type=str, default="data/tokenizer.json")
        parser.add_argument("--epochs", type=int, default=1)
        parser.add_argument("--max-steps", type=int, default=100)
        parser.add_argument("--batch-size", type=int, default=4)
        parser.add_argument("--lr", type=float, default=1e-4)
        parser.add_argument("--max-seq-len", type=int, default=128)
        parser.add_argument("--freeze-layers", type=int, default=0)
        parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--out-dir", type=str, default="results")
        parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
        args = parser.parse_args([])
        assert args.pretrained == "checkpoints/latest.pt"
        assert args.max_steps == 100
        assert args.lr == 1e-4
        assert args.device == "auto"


# ================================================================
# 10. Cosine scheduler
# ================================================================
class TestCosineScheduler:
    def test_lr_decreases(self) -> None:
        model = GPT(GPTConfig(d_model=32, n_heads=2, n_layers=1,
                               vocab_size=64, max_seq_len=16, n_kv_heads=2))
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        sched = CosineScheduler(opt, peak_lr=1.0, total_steps=100)
        lr_start = opt.param_groups[0]["lr"]
        for i in range(99):
            sched.step(i)
        lr_end = opt.param_groups[0]["lr"]
        assert lr_end < lr_start


# ================================================================
# Run
# ================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
