#!/usr/bin/env python3
"""Tests for step11/evaluate.py — perplexity / LoRA vs full comparison."""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys

import torch
from torch.utils.data import DataLoader

_step11_dir = pathlib.Path(__file__).parent.parent / "step11"
_spec = importlib.util.spec_from_file_location(
    "step11.evaluate", _step11_dir / "evaluate.py"
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
sys.modules["step11.evaluate"] = _mod
_spec.loader.exec_module(_mod)


def _write_dataset(path: pathlib.Path, n: int = 12) -> pathlib.Path:
    rows = []
    for i in range(n):
        rows.append(
            {
                "instruction": f"指令{i}：请回答下面的问题",
                "input": f"输入内容 {i}",
                "output": f"这是第 {i} 条回答。",
            }
        )
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _build_checkpoint(
    dataset_path: pathlib.Path,
    tmp_path: pathlib.Path,
    apply_lora: bool = True,
) -> tuple[pathlib.Path, object]:
    tok = _mod.build_tokenizer(dataset_path)
    vocab = tok.vocab_size_actual()
    cfg = _mod.DecoderOnlyLMConfig(
        d_model=32, n_heads=2, n_layers=1, vocab_size=vocab,
        max_seq_len=16, lora_rank=2, lora_alpha=4.0,
        dropout=0.0, lora_dropout=0.0, apply_lora=apply_lora,
    )
    model = _mod.DecoderOnlyLM(cfg)
    ckpt_path = tmp_path / ("ckpt_lora.pt" if apply_lora else "ckpt_full.pt")
    torch.save(
        {
            "epoch": 1,
            "loss": 2.0,
            "model_state_dict": model.state_dict(),
            "model_config": {
                "d_model": 32, "n_heads": 2, "n_layers": 1,
                "vocab_size": vocab, "lora_rank": 2,
                "lora_alpha": 4.0, "apply_lora": apply_lora,
            },
            "config": {"max_seq_len": 16, "vocab_size": vocab},
        },
        ckpt_path,
    )
    return ckpt_path, tok


class TestHelpers:
    def test_safe_ppl(self) -> None:
        assert math.isclose(_mod.safe_ppl(0.0), 1.0)
        assert math.isclose(_mod.safe_ppl(1.0), math.e)
        assert _mod.safe_ppl(100.0) == float("inf")

    def test_infer_max_seq_len(self) -> None:
        assert _mod.infer_max_seq_len({}) == 256
        sd = {"blocks.0.attn.rope_cos": torch.zeros(1, 1, 64, 8)}
        assert _mod.infer_max_seq_len(sd) == 64


class TestDatasetSplit:
    def test_eval_subset_is_disjoint_and_sized(self, tmp_path: pathlib.Path) -> None:
        path = _write_dataset(tmp_path / "data.jsonl", n=20)
        tok = _mod.build_tokenizer(path)
        dataset, subset = _mod.build_dataset(
            path, tok, max_seq_len=16, eval_ratio=0.2
        )
        assert len(dataset) == 20
        assert len(subset) == 4
        eval_indices = set(subset.indices)
        assert eval_indices == {16, 17, 18, 19}


class TestEndToEnd:
    def test_summarize_checkpoint(self, tmp_path: pathlib.Path) -> None:
        path = _write_dataset(tmp_path / "data.jsonl")
        ckpt_path, tok = _build_checkpoint(path, tmp_path)

        dataset, subset = _mod.build_dataset(
            path, tok, max_seq_len=16, eval_ratio=0.25
        )
        loader = DataLoader(subset, batch_size=2, shuffle=False)

        result = _mod.summarize_checkpoint(
            "model", ckpt_path, loader, tok, "cpu",
            ["指令：请回答下面的问题\n输出："],
        )

        assert result["name"] == "model"
        assert result["total_params"] > 0
        assert result["trainable_params"] > 0
        assert math.isfinite(result["eval_loss"])
        assert result["eval_loss"] > 0
        assert result["eval_ppl"] > 1
        assert len(result["samples"]) == 1
        assert result["samples"][0]["prompt"].startswith("指令")

    def test_greedy_generation_is_deterministic(
        self, tmp_path: pathlib.Path
    ) -> None:
        path = _write_dataset(tmp_path / "data.jsonl")
        ckpt_path, tok = _build_checkpoint(path, tmp_path)
        model, _ = _mod.load_checkpoint_model(ckpt_path, "cpu")

        a = _mod.generate_samples(model, tok, ["指令：请回答"], "cpu", 8)
        b = _mod.generate_samples(model, tok, ["指令：请回答"], "cpu", 8)
        assert a == b

    def test_baseline_comparison_produces_two_rows(
        self, tmp_path: pathlib.Path
    ) -> None:
        path = _write_dataset(tmp_path / "data.jsonl")
        lora_ckpt, tok = _build_checkpoint(path, tmp_path, apply_lora=True)
        full_ckpt, _ = _build_checkpoint(path, tmp_path, apply_lora=False)

        dataset, subset = _mod.build_dataset(
            path, tok, max_seq_len=16, eval_ratio=0.25
        )
        loader = DataLoader(subset, batch_size=2, shuffle=False)

        lora = _mod.summarize_checkpoint(
            "model", lora_ckpt, loader, tok, "cpu", []
        )
        full = _mod.summarize_checkpoint(
            "baseline", full_ckpt, loader, tok, "cpu", []
        )
        assert lora["trainable_params"] < full["trainable_params"]
        assert math.isfinite(lora["eval_loss"])
        assert math.isfinite(full["eval_loss"])
