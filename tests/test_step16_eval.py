#!/usr/bin/env python3
"""Tests for step16 eval layer: judge, harness, report, ablation table.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step16_eval.py -q
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Fix sys.path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).parent.parent
_STEP16 = _PROJECT_ROOT / "step16"
if str(_STEP16) not in sys.path:
    sys.path.insert(0, str(_STEP16))

from judge import JudgeClient  # noqa: E402
from eval_harness import run_harness, load_config, _resolve  # noqa: E402
from report import write_report  # noqa: E402
from ablation_table import build_ablation, to_markdown, read_json_safe  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_adapter(tmp_path: Path, step: int = 11) -> Any:
    """Create a minimal fake adapter that satisfies the ModelAdapter protocol."""
    from adapters import EvalRecord, build_record

    class FakeAdapter:
        name = f"step{step}"
        tokenizer_name = "FakeTokenizer"

        def __init__(self):
            self._warns: list[str] = []

        def eval_ppl(self, samples, max_seq_len=128) -> dict:
            import math as _math
            n = len(samples)
            # Deterministic fake PPL ~2.718 (e)
            return {"nll": n * 1.0, "tokens": n * 10, "chars": n * 30,
                    "ppl": _math.e, "bpc": 1.0 / 3.0}

        def generate(self, prompts, max_new_tokens=40) -> list[str]:
            return ["fake_output"] * len(prompts)

        @property
        def warnings(self):
            return list(self._warns)

    return FakeAdapter()


def _make_fake_record(step: int = 11) -> dict:
    return {
        "step": step,
        "artifact": "fake.pt",
        "source": "measured",
        "device": "cpu",
        "tokenizer": "FakeTokenizer",
        "dataset": "tasks+n=5,ppl+n=3",
        "metrics": {"ppl": 2.718, "bpc": 0.333, "em": 0.4, "char_f1": 0.5,
                    "avg_rule_score": 0.6, "judge_mean": 3.5, "n": 5},
        "warnings": [],
        "config": {},
        "timestamp": "2024-01-01T00:00:00",
        "dataset_hash": "abc123",
    }


# ---------------------------------------------------------------------------
# 1. JudgeClient tests
# ---------------------------------------------------------------------------

class TestJudgeClient:
    def test_mock_pointwise_perfect_match(self) -> None:
        client = JudgeClient(mode="mock")
        result = client.pointwise("你好", "你好", "你好")
        assert result["score"] == 5
        assert result["reason"] != ""
        assert "raw" in result

    def test_mock_pointwise_empty_output(self) -> None:
        client = JudgeClient(mode="mock")
        result = client.pointwise("你好", "", "你好")
        assert result["score"] == 1

    def test_mock_pointwise_different(self) -> None:
        client = JudgeClient(mode="mock")
        result = client.pointwise("翻译 hello", "bonjour", "hello")
        # Should get a moderate score since bigram overlap is low
        assert 1 <= result["score"] <= 5

    def test_mock_pairwise(self) -> None:
        client = JudgeClient(mode="mock")
        result = client.pairwise("你好", "你好世界", "hello world", "你好世界")
        assert result["winner"] in ("A", "B", "Tie")
        assert isinstance(result["consistent"], bool)
        assert "raw" in result

    def test_mock_pairwise_equal_scores(self) -> None:
        client = JudgeClient(mode="mock")
        result = client.pairwise("你好", "abc", "abc", "abc")
        assert result["winner"] == "Tie"
        assert result["consistent"] is True

    def test_cache_write_read(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "cache.jsonl"
        client = JudgeClient(mode="mock", cache_path=cache_file)
        r1 = client.pointwise("p1", "o1", "r1")
        r2 = client.pointwise("p1", "o1", "r1")  # cached
        assert not r1.get("cached")
        assert r2.get("cached") is True
        assert cache_file.exists()
        lines = cache_file.read_text().strip().split("\n")
        assert len(lines) == 1

    def test_invalid_json_fallback(self, tmp_path: Path) -> None:
        """OpenAI mode with unreachable URL should fallback to mock + warning."""
        import warnings
        client = JudgeClient(
            mode="openai",
            base_url="http://127.0.0.1:1",
            model="fake",
            cache_path=tmp_path / "cache.jsonl",
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = client.pointwise("p", "o", "r")
        # Should fallback to mock
        assert result["score"] >= 1 and result["score"] <= 5
        # Should have at least one warning
        assert any("failed" in str(x.message).lower() or "invalid json" in str(x.message).lower()
                   for x in w)

    def test_cohen_kappa_hand_case(self) -> None:
        human = [5, 4, 3, 2, 1]
        judge = [5, 4, 3, 2, 1]
        kappa = JudgeClient.cohen_kappa(human, judge)
        assert kappa == 1.0  # perfect agreement

    def test_cohen_kappa_random(self) -> None:
        human = [1, 2, 3, 4, 5]
        judge = [5, 4, 3, 2, 1]
        kappa = JudgeClient.cohen_kappa(human, judge)
        # Negative or low kappa (inverse correlation)
        assert kappa < 0.5

    def test_cohen_kappa_empty(self) -> None:
        assert math.isnan(JudgeClient.cohen_kappa([], []))

    def test_flush_raw(self, tmp_path: Path) -> None:
        client = JudgeClient(mode="mock")
        client.pointwise("p", "o", "r")
        raw_path = tmp_path / "raw.jsonl"
        client.flush_raw(raw_path)
        assert raw_path.exists()
        lines = raw_path.read_text().strip().split("\n")
        assert len(lines) >= 1

    def test_meta(self) -> None:
        client = JudgeClient(mode="mock", model="test-model")
        meta = client.meta()
        assert meta["mode"] == "mock"
        assert meta["model"] == "test-model"

    def test_invalid_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            JudgeClient(mode="invalid")


# ---------------------------------------------------------------------------
# 2. Eval harness end-to-end
# ---------------------------------------------------------------------------

class TestEvalHarness:
    def test_run_harness_fake_adapter(self, tmp_path: Path) -> None:
        """End-to-end harness with a fake adapter and mock judge."""
        import sys
        # Patch make_adapter to return our fake
        from eval_harness import run_harness
        from adapters import make_adapter as orig_make_adapter

        fake = _make_fake_adapter(tmp_path, step=11)

        def patched_make_adapter(*args, **kwargs):
            step = args[0] if args else kwargs.get("step")
            if step == 11:
                return fake
            return orig_make_adapter(*args, **kwargs)

        import eval_harness as eh
        eh.make_adapter = patched_make_adapter

        cfg = {
            "alpaca_path": str(_STEP16.parent / "step11" / "data" / "alpaca_style.jsonl"),
            "train_text_path": str(_STEP16.parent / "step12" / "data" / "train.txt"),
            "task_set_path": str(tmp_path / "tasks.jsonl"),
            "bootstrap": {"n": 100, "alpha": 0.05},
            "steps": [11],
            "models": {
                "step11": {
                    "mode": "measured",
                    "checkpoint": str(tmp_path / "fake.pt"),
                    "data_path": str(_STEP16.parent / "step11" / "data" / "alpaca_style.jsonl"),
                }
            },
            "judge": {"mode": "mock", "model": "mock-model"},
            "contamination": {"ngram": 13},
        }
        cfg_path = tmp_path / "cfg.yaml"
        import yaml
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f)

        summary = run_harness(
            config_path=cfg_path,
            steps=[11],
            limit=5,
            judge_mode="mock",
            device="cpu",
            out_dir=tmp_path / "out",
        )

        assert "records" in summary
        assert len(summary["records"]) == 1
        rec = summary["records"][0]
        assert rec["step"] == 11
        assert rec["source"] == "measured"
        assert "ppl" in rec["metrics"]
        assert "em" in rec["metrics"]
        assert "judge_meta" in summary
        assert "warnings" in summary
        assert (tmp_path / "out" / "summary.json").exists()
        assert (tmp_path / "out" / "report.md").exists()

    def test_step12_historical_warning(self, tmp_path: Path) -> None:
        """Step 12 with historical mode should produce a record with source=historical."""
        from eval_harness import run_harness
        import yaml

        cfg = {
            "alpaca_path": str(_STEP16.parent / "step11" / "data" / "alpaca_style.jsonl"),
            "train_text_path": str(_STEP16.parent / "step12" / "data" / "train.txt"),
            "task_set_path": str(tmp_path / "tasks.jsonl"),
            "bootstrap": {"n": 100, "alpha": 0.05},
            "steps": [12],
            "models": {
                "step12": {"mode": "historical"}
            },
            "judge": {"mode": "off"},
            "contamination": None,
        }
        cfg_path = tmp_path / "cfg.yaml"
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f)

        summary = run_harness(
            config_path=cfg_path,
            steps=[12],
            limit=3,
            judge_mode="off",
            device="cpu",
            out_dir=tmp_path / "out",
        )
        assert len(summary["records"]) == 1
        assert summary["records"][0]["step"] == 12
        assert summary["records"][0]["source"] == "historical"

    def test_step15_benchmark_preference(self, tmp_path: Path) -> None:
        """Step 15 should load benchmark.json and prefer it over individual JSONs."""
        from eval_harness import run_harness
        import yaml
        from adapters import load_historical as orig_load_historical

        # Patch load_historical in the eval_harness module namespace
        import eval_harness as eh
        orig = eh.load_historical

        def patched_load_historical(step, root=""):
            if step == 15:
                return orig_load_historical(step, tmp_path)
            return orig_load_historical(step, root)

        eh.load_historical = patched_load_historical
        try:
            # Create a fake benchmark.json
            bench_dir = tmp_path / "step15" / "results"
            bench_dir.mkdir(parents=True)
            (bench_dir / "benchmark.json").write_text(json.dumps({
                "fp32": {"ppl": 10.0, "storage_mb": 16.0},
                "ptq_int8": {"ppl": 10.1, "compression_ratio": 3.9},
            }))

            cfg = {
                "alpaca_path": str(_STEP16.parent / "step11" / "data" / "alpaca_style.jsonl"),
                "train_text_path": str(_STEP16.parent / "step12" / "data" / "train.txt"),
                "task_set_path": str(tmp_path / "tasks.jsonl"),
                "bootstrap": {"n": 100, "alpha": 0.05},
                "steps": [15],
                "models": {
                    "step15": {"mode": "historical"}
                },
                "judge": {"mode": "off"},
                "contamination": None,
            }
            cfg_path = tmp_path / "cfg.yaml"
            with open(cfg_path, "w") as f:
                yaml.dump(cfg, f)

            summary = run_harness(
                config_path=cfg_path,
                steps=[15],
                limit=3,
                judge_mode="off",
                device="cpu",
                out_dir=tmp_path / "out",
            )
            assert len(summary["records"]) == 1
            rec = summary["records"][0]
            assert rec["step"] == 15
            assert rec["source"] == "historical"
            # benchmark.json keeps per-method results; top-level ppl uses fp32
            assert rec["metrics"].get("ppl") == 10.0
            assert rec["metrics"]["methods"]["ptq_int8"]["ppl"] == 10.1
            assert rec["metrics"]["methods"]["ptq_int8"]["compression_ratio"] == 3.9
        finally:
            eh.load_historical = orig

    def test_cli_help(self) -> None:
        """eval_harness.py --help should exit cleanly."""
        import subprocess
        result = subprocess.run(
            [_PROJECT_ROOT / ".env" / "bin" / "python",
             str(_STEP16 / "eval_harness.py"), "--help"],
            capture_output=True, text=True, timeout=10,
            env={"CUDA_VISIBLE_DEVICES": ""},
        )
        assert result.returncode == 0
        assert "--config" in result.stdout
        assert "--steps" in result.stdout


# ---------------------------------------------------------------------------
# 3. Report tests
# ---------------------------------------------------------------------------

class TestReport:
    def test_write_report_contains_sections(self, tmp_path: Path) -> None:
        summary = {
            "timestamp": "2024-01-01T00:00:00+00:00",
            "commit": "abc1234",
            "device": "cpu",
            "steps_evaluated": [11, 12],
            "dataset_hash": "hash123",
            "n_ppl_samples": 10,
            "n_task_samples": 50,
            "judge_meta": {"mode": "mock", "model": "mock-model", "base_url": "", "cache_hits": 0},
            "records": [
                _make_fake_record(11),
                _make_fake_record(12),
            ],
            "warnings": ["test warning"],
            "contamination": {
                "overlap_rate": 0.02,
                "matched_samples": 1,
                "max_common_len": 15,
                "suspicious": [(0, "ABCDEF")],
            },
        }
        out_path = tmp_path / "report.md"
        write_report(summary, summary["contamination"], summary["judge_meta"], out_path)
        text = out_path.read_text(encoding="utf-8")

        # Check required sections
        assert "评估报告" in text or "# " in text
        assert "数据集" in text
        assert "主要指标" in text or "PPL" in text
        assert "Judge" in text or "judge" in text.lower()
        assert "污染" in text or "Contamination" in text.lower() or "contamination" in text.lower()
        assert "警告" in text or "Warnings" in text.lower()
        assert "复现" in text or "Reproduce" in text.lower()
        assert "不可比" in text or "incomparab" in text.lower() or "tokenizer" in text.lower()

    def test_write_report_no_contamination(self, tmp_path: Path) -> None:
        summary = {
            "timestamp": "2024-01-01T00:00:00+00:00",
            "commit": "abc",
            "device": "cpu",
            "steps_evaluated": [11],
            "dataset_hash": "h",
            "n_ppl_samples": 5,
            "n_task_samples": 10,
            "judge_meta": {},
            "records": [_make_fake_record(11)],
            "warnings": [],
        }
        out_path = tmp_path / "report.md"
        write_report(summary, None, summary["judge_meta"], out_path)
        assert out_path.exists()
        assert out_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Ablation table tests
# ---------------------------------------------------------------------------

class TestAblationTable:
    def test_build_ablation_missing_files(self, tmp_path: Path) -> None:
        """Should tolerate all missing result files gracefully."""
        table = build_ablation(tmp_path)
        # All steps should have some entry (even if missing)
        for step in ("step12", "step13", "step14", "step15"):
            assert step in table

    def test_build_ablation_with_pretrain(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "step12" / "results"
        results_dir.mkdir(parents=True)
        (results_dir / "pretrain.json").write_text(json.dumps({
            "best_val_loss": 2.5,
            "total_steps": 30,
            "records": [{"step": 1, "train_loss": 3.0}],
        }))
        table = build_ablation(tmp_path)
        assert table["step12"]["source"] == "historical"
        assert table["step12"]["best_val_loss"] == 2.5

    def test_to_markdown(self, tmp_path: Path) -> None:
        table = {
            "step12": {"source": "historical", "best_val_loss": 2.5, "total_steps": 30},
            "step13": {"source": "missing", "note": "no results"},
        }
        md = to_markdown(table)
        assert "| Step |" in md
        assert "step12" in md
        assert "step13" in md
        assert "2.5" in md

    def test_read_json_safe_missing(self, tmp_path: Path) -> None:
        assert read_json_safe(tmp_path / "nonexistent.json") is None

    def test_read_json_safe_invalid(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.json"
        p.write_text("{not valid json")
        assert read_json_safe(p) is None


# ---------------------------------------------------------------------------
# 5. Config loader tests
# ---------------------------------------------------------------------------

class TestConfigLoader:
    def test_load_config_resolves_paths(self, tmp_path: Path) -> None:
        import yaml
        cfg = {
            "alpaca_path": "../step11/data/alpaca_style.jsonl",
            "train_text_path": "../step12/data/train.txt",
            "models": {
                "step11": {
                    "mode": "measured",
                    "checkpoint": "../step11/checkpoints/latest.pt",
                    "data_path": "../step11/data/alpaca_style.jsonl",
                }
            },
        }
        cfg_path = tmp_path / "test_cfg.yaml"
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f)
        loaded = load_config(cfg_path)
        expected_alpaca = _PROJECT_ROOT / "step11" / "data" / "alpaca_style.jsonl"
        expected_ckpt = _PROJECT_ROOT / "step11" / "checkpoints" / "latest.pt"
        assert loaded["alpaca_path"] == expected_alpaca
        assert loaded["models"]["step11"]["checkpoint"] == expected_ckpt


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
