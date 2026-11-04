#!/usr/bin/env python3
"""Tests for step11/prepare_data.py — deterministic SFT data builder."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

_step11_dir = pathlib.Path(__file__).parent.parent / "step11"
_spec = importlib.util.spec_from_file_location(
    "step11.prepare_data", _step11_dir / "prepare_data.py"
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
sys.modules["step11.prepare_data"] = _mod
_spec.loader.exec_module(_mod)


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class TestSeedAndSynthesis:
    def test_seed_file_is_complete(self) -> None:
        seeds = _mod.load_seed(_mod.SEED_PATH)
        assert len(seeds) >= 60
        for s in seeds:
            assert _mod.REQUIRED_KEYS <= set(s)

    def test_synthesize_is_deterministic_and_unique(self) -> None:
        a, counts_a = _mod.synthesize(120, seed=42)
        b, counts_b = _mod.synthesize(120, seed=42)
        assert a == b
        assert counts_a == counts_b
        keys = {_mod._hash_key(s) for s in a}
        assert len(keys) == len(a), "synthesize() must not emit duplicates"

    def test_expanded_dataset_size(self) -> None:
        seeds = _mod.load_seed(_mod.SEED_PATH)
        synth, _ = _mod.synthesize(330, seed=42)
        merged = _mod.deduplicate(seeds + synth)
        assert len(merged) >= 380, f"expected >=380 unique samples, got {len(merged)}"

    def test_all_samples_have_required_fields(self) -> None:
        synth, _ = _mod.synthesize(60, seed=7)
        for s in synth:
            assert isinstance(s["instruction"], str) and s["instruction"].strip()
            assert isinstance(s["input"], str)
            assert isinstance(s["output"], str) and s["output"].strip()


class TestValidation:
    def test_validate_rejects_missing_fields(self) -> None:
        issues = _mod.validate([{"instruction": "x"}])
        assert issues

    def test_validate_rejects_duplicates(self) -> None:
        row = {"instruction": "i", "input": "", "output": "o"}
        issues = _mod.validate([row, dict(row)])
        assert any("重复" in i for i in issues)

    def test_validate_accepts_good_rows(self) -> None:
        rows = [
            {"instruction": "翻译", "input": "", "output": "translate"},
            {"instruction": "总结", "input": "text", "output": "summary"},
        ]
        assert _mod.validate(rows) == []

    def test_check_returns_zero_for_valid_file(self, tmp_path: pathlib.Path) -> None:
        path = tmp_path / "ok.jsonl"
        _write_jsonl(
            path,
            [{"instruction": "i", "input": "", "output": "o"}],
        )
        assert _mod.cmd_check(path) == 0

    def test_check_returns_one_for_malformed_line(
        self, tmp_path: pathlib.Path
    ) -> None:
        path = tmp_path / "bad.jsonl"
        _write_jsonl(path, [{"instruction": "i", "input": "", "output": "o"}])
        with open(path, "a", encoding="utf-8") as f:
            f.write("not-json\n")
            f.write('{"instruction": "missing-output"}\n')
        assert _mod.cmd_check(path) == 1

    def test_check_returns_one_for_missing_file(self, tmp_path: pathlib.Path) -> None:
        assert _mod.cmd_check(tmp_path / "nope.jsonl") == 1


class TestSaveRoundTrip:
    def test_save_and_reload(self, tmp_path: pathlib.Path) -> None:
        samples = [
            {"instruction": "i1", "input": "", "output": "o1"},
            {"instruction": "i2", "input": "ctx", "output": "o2"},
        ]
        out = tmp_path / "nested" / "data.jsonl"
        _mod.save_samples(samples, out)
        assert out.exists()
        reloaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
        assert reloaded == samples


class TestCategoryStats:
    def test_categories_are_detected(self) -> None:
        rows = [
            {"instruction": "将以下中文翻译成英文：你好", "input": "", "output": "hello"},
            {"instruction": "总结以下段落", "input": "x", "output": "y"},
            {"instruction": "判断以下评论的情感倾向", "input": "x", "output": "正面"},
            {"instruction": "从以下文本中提取关键信息", "input": "x", "output": "y"},
        ]
        stats = _mod.compute_stats(rows)
        counts = stats["category_counts"]
        assert counts.get("翻译") == 1
        assert counts.get("摘要") == 1
        assert counts.get("分类") == 1
        assert counts.get("抽取") == 1
        assert "其他" not in counts
