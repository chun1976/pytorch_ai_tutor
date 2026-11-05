#!/usr/bin/env python3
"""Tests for step16 core layers: datasets, metrics, adapters, contamination."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch

# ---------------------------------------------------------------------------
# Fix sys.path so step16 is importable from tests/
# ---------------------------------------------------------------------------
_SYS_PATH = Path(__file__).parent.parent
_STEP16 = _SYS_PATH / "step16"
if str(_STEP16) not in sys.path:
    sys.path.insert(0, str(_STEP16))

from datasets import Sample, load_ppl_samples, build_task_set, write_task_set, dataset_hash  # noqa: E402
from metrics import (  # noqa: E402
    perplexity_from_nll,
    bits_per_char,
    exact_match,
    char_f1,
    rule_judge,
    bootstrap_ci,
    aggregate_metric,
)
from adapters import (  # noqa: E402
    EvalRecord,
    Step11Adapter,
    Step12Adapter,
    load_historical,
    build_record,
    make_adapter,
)
from contamination import ngram_overlap  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers — create tiny checkpoints without polluting sys.modules
# ---------------------------------------------------------------------------

def _load_by_path(step_dir: Path, module_name: str, filename: str):
    """Load a module by file path using a unique sys.modules key."""
    # Also ensure step_dir is on sys.path so 'from model import ...' works
    # when the module itself uses relative imports or bare imports.
    path = step_dir / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_step11_ckpt(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal step11 checkpoint + mini alpaca jsonl."""
    s11 = _SYS_PATH / "step11"
    # Mimic step13/_step11.py pattern: install "model" before loading sft_lora
    _orig_model = sys.modules.get("model")
    model_mod = _load_by_path(s11, "s16_test_s11_model", "model.py")
    sys.modules["model"] = model_mod
    try:
        sft_mod = _load_by_path(s11, "s16_test_s11_sft", "sft_lora.py")
    finally:
        if _orig_model is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = _orig_model

    DecoderOnlyLM = model_mod.DecoderOnlyLM
    DecoderOnlyLMConfig = model_mod.DecoderOnlyLMConfig

    cfg = DecoderOnlyLMConfig(
        d_model=32, n_heads=4, n_layers=1, vocab_size=64,
        max_seq_len=32, apply_lora=False,
    )
    model = DecoderOnlyLM(cfg)
    model.eval()
    sd = model.state_dict()

    ckpt = {
        "epoch": 1, "loss": 1.0,
        "model_state_dict": sd,
        "config": {
            "d_model": 32, "n_heads": 4, "n_layers": 1,
            "vocab_size": 64, "max_seq_len": 32, "apply_lora": False,
        },
        "model_config": {"d_model": 32, "n_heads": 4, "n_layers": 1, "vocab_size": 64},
    }
    ckpt_path = tmp_path / "tiny_step11.pt"
    torch.save(ckpt, ckpt_path)

    # Mini alpaca-style jsonl for tokenizer training
    data_path = tmp_path / "mini_alpaca.jsonl"
    with open(data_path, "w", encoding="utf-8") as f:
        for i in range(20):
            f.write(json.dumps({
                "instruction": f"task_{i}",
                "input": "",
                "output": f"output_{i}",
            }, ensure_ascii=False) + "\n")
    return ckpt_path, data_path


def _make_tiny_step12_ckpt(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal step12 checkpoint + BPE tokenizer."""
    s12 = _SYS_PATH / "step12"
    model_mod = _load_by_path(s12, "s16_test_s12_model", "model.py")
    tok_mod = _load_by_path(s12, "s16_test_s12_tok", "tokenizer.py")

    GPT = model_mod.GPT
    GPTConfig = model_mod.GPTConfig
    BPETokenizer = tok_mod.BPETokenizer

    cfg = GPTConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=64,
                    max_seq_len=32, n_kv_heads=4)
    model = GPT(cfg)
    model.eval()
    sd = model.state_dict()
    ckpt = {
        "epoch": 1, "model_state_dict": sd,
        "config": {"d_model": 32, "n_heads": 4, "n_layers": 1,
                   "vocab_size": 64, "max_seq_len": 32, "n_kv_heads": 4},
    }
    ckpt_path = tmp_path / "tiny_step12.pt"
    torch.save(ckpt, ckpt_path)

    tok = BPETokenizer(vocab_size=64)
    tok.train_char_level(["hello world test data abc"])
    tok_path = tmp_path / "tiny_tok.json"
    tok.save(tok_path)
    return ckpt_path, tok_path


# ---------------------------------------------------------------------------
# 1. Metrics tests
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_perplexity_basic(self) -> None:
        # nll_total=0 → ppl=1
        assert perplexity_from_nll(0.0, 100) == 1.0
        # avg_nll=ln(2) per token → ppl=2  (total_nll = tokens * ln(2))
        assert abs(perplexity_from_nll(100 * math.log(2), 100) - 2.0) < 1e-6
        # overflow guard
        assert perplexity_from_nll(100.0, 1) == float("inf")
        # zero tokens → nan
        assert math.isnan(perplexity_from_nll(10.0, 0))

    def test_bits_per_char(self) -> None:
        # nll = ln(2) * chars → bpc = 1
        chars = 10
        nll = math.log(2) * chars
        assert abs(bits_per_char(nll, 100, chars) - 1.0) < 1e-6
        assert math.isnan(bits_per_char(10.0, 100, 0))

    def test_exact_match(self) -> None:
        assert exact_match(["a", "b"], ["a", "b"]) == 1.0
        assert exact_match(["a", "b"], ["a", "c"]) == 0.5
        assert math.isnan(exact_match([], []))

    def test_char_f1(self) -> None:
        assert abs(char_f1(["abc"], ["abc"]) - 1.0) < 1e-6
        assert char_f1(["abc"], ["xyz"]) == 0.0

    def test_rule_judge(self) -> None:
        assert abs(rule_judge("", "hello", "hello") - 1.0) < 1e-6
        assert rule_judge("", "", "ref") == 0.0
        score = rule_judge("", "a" * 100, "a")
        assert 0.0 < score < 1.0

    def test_bootstrap_determinism(self) -> None:
        # Use > 30 values so unstable=False
        vals = list(range(1, 36))  # 35 values
        r1 = bootstrap_ci(vals, n=500, seed=42)
        r2 = bootstrap_ci(vals, n=500, seed=42)
        assert r1["mean"] == r2["mean"]
        assert r1["lo"] == r2["lo"]
        assert r1["hi"] == r2["hi"]
        assert not r1["unstable"]

    def test_bootstrap_unstable(self) -> None:
        r = bootstrap_ci([1.0], n=100, seed=42)
        assert r["unstable"] is True

    def test_bootstrap_coverage(self) -> None:
        """CI should contain the sample mean (always true for percentile CI)."""
        rng = random.Random(99)
        vals = [rng.gauss(0, 1) for _ in range(200)]
        r = bootstrap_ci(vals, n=1000, seed=42)
        assert r["lo"] <= r["mean"] <= r["hi"]

    def test_aggregate_metric(self) -> None:
        r = aggregate_metric([1.0, 2.0, 3.0], ci=True)
        assert abs(r["mean"] - 2.0) < 1e-6
        assert "lo" in r and "hi" in r


# ---------------------------------------------------------------------------
# 2. Dataset tests
# ---------------------------------------------------------------------------

class TestDatasets:
    def test_sample_roundtrip(self) -> None:
        s = Sample(prompt="p", response="r", reference="ref", task="t", meta={"k": "v"})
        d = s.to_dict()
        s2 = Sample.from_dict(d)
        assert s2.prompt == "p" and s2.reference == "ref" and s2.task == "t"

    def test_load_ppl_samples_deterministic(self) -> None:
        alpaca = _STEP16.parent / "step11" / "data" / "alpaca_style.jsonl"
        if not alpaca.exists():
            pytest.skip("alpaca_style.jsonl not found")
        s1 = load_ppl_samples(alpaca, ratio=0.1, seed=42)
        s2 = load_ppl_samples(alpaca, ratio=0.1, seed=42)
        assert len(s1) == len(s2)
        assert s1[0].prompt == s2[0].prompt
        assert "\n\n输出：" in s1[0].prompt or "输入：" in s1[0].prompt

    def test_load_ppl_samples_no_shuffled(self) -> None:
        """Default seed=42 -> no shuffle, last-10% holdout."""
        alpaca = _STEP16.parent / "step11" / "data" / "alpaca_style.jsonl"
        if not alpaca.exists():
            pytest.skip("alpaca_style.jsonl not found")
        samples = load_ppl_samples(alpaca, ratio=0.1, seed=42)
        assert len(samples) >= 30  # 389 * 0.1 ≈ 39
        assert all(s.reference for s in samples), "All samples must have reference"

    def test_dataset_hash_deterministic(self) -> None:
        samples = [Sample("p", "r", "ref", "t")]
        h1 = dataset_hash(samples)
        h2 = dataset_hash(samples)
        assert h1 == h2
        assert len(h1) == 64  # SHA256 hex

    def test_dataset_hash_differs_on_content(self) -> None:
        s1 = [Sample("p", "r", "ref1", "t")]
        s2 = [Sample("p", "r", "ref2", "t")]
        assert dataset_hash(s1) != dataset_hash(s2)

    def test_build_task_set_counts(self) -> None:
        tasks = build_task_set()
        assert len(tasks) >= 50  # at least 10 × 5 categories
        counts: dict[str, int] = {}
        for s in tasks:
            counts[s.task] = counts.get(s.task, 0) + 1
        for cat in ("arithmetic", "translation", "summary", "extraction", "classification"):
            assert counts.get(cat, 0) >= 10, f"{cat} has only {counts.get(cat, 0)}"

    def test_task_set_deterministic(self) -> None:
        t1 = build_task_set()
        t2 = build_task_set()
        assert len(t1) == len(t2)
        assert t1[0].prompt == t2[0].prompt
        assert t1[0].reference == t2[0].reference

    def test_write_and_read_task_set(self, tmp_path: Path) -> None:
        tasks = build_task_set()
        out = tmp_path / "tasks.jsonl"
        write_task_set(out, tasks)
        assert out.exists()
        lines = out.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == len(tasks)
        loaded = [Sample.from_jsonl_line(l) for l in lines]
        assert loaded[0].task == tasks[0].task


# ---------------------------------------------------------------------------
# 3. Contamination tests
# ---------------------------------------------------------------------------

class TestContamination:
    def test_clean_text_zero_overlap(self) -> None:
        train = "this is a completely unique training corpus with no overlap"
        eval_texts = ["totally different eval text here now"]
        result = ngram_overlap(train, eval_texts, n=13)
        assert result["overlap_rate"] == 0.0
        assert result["matched_samples"] == 0

    def test_inject_exact_13_gram_detected(self) -> None:
        shared_13 = "ABCDEFGHIJKLM"
        train = f"before {shared_13} after"
        eval_texts = [f"start {shared_13} end"]
        result = ngram_overlap(train, eval_texts, n=13)
        assert result["overlap_rate"] > 0
        assert result["matched_samples"] >= 1
        suspicious_texts = [sg for _, sg in result["suspicious"]]
        assert any(shared_13 in sg for sg in suspicious_texts)

    def test_short_texts_handled(self) -> None:
        result = ngram_overlap("hi", ["hello"], n=13)
        assert result["overlap_rate"] == 0.0

    def test_empty_eval(self) -> None:
        result = ngram_overlap("some training text", [], n=13)
        assert result["overlap_rate"] == 0.0


# ---------------------------------------------------------------------------
# 4. Adapter tests
# ---------------------------------------------------------------------------

class TestAdapters:
    def test_step11_adapter_eval_ppl(self, tmp_path: Path) -> None:
        ckpt_path, data_path = _make_tiny_step11_ckpt(tmp_path)
        adapter = Step11Adapter(ckpt_path, data_path, device="cpu")
        assert adapter.name == "step11"
        samples = [
            Sample(prompt="task_0\n\n输出：", response="", reference="output_0", task="test"),
            Sample(prompt="task_1\n\n输出：", response="", reference="output_1", task="test"),
        ]
        result = adapter.eval_ppl(samples, max_seq_len=32)
        assert "nll" in result
        assert "ppl" in result
        assert "bpc" in result
        assert result["tokens"] > 0
        assert result["ppl"] > 0
        assert not adapter.warnings

    def test_step11_adapter_missing_checkpoint(self, tmp_path: Path) -> None:
        adapter = Step11Adapter(tmp_path / "missing.pt", tmp_path / "x.jsonl", device="cpu")
        assert adapter.warnings
        result = adapter.eval_ppl([], max_seq_len=16)
        assert math.isnan(result["ppl"])

    def test_step12_adapter_eval_ppl(self, tmp_path: Path) -> None:
        ckpt_path, tok_path = _make_tiny_step12_ckpt(tmp_path)
        adapter = Step12Adapter(ckpt_path, tok_path, device="cpu")
        assert adapter.name == "step12"
        samples = [
            Sample(prompt="hello world", response="", reference="goodbye world", task="test"),
        ]
        result = adapter.eval_ppl(samples, max_seq_len=32)
        assert "nll" in result
        assert result["ppl"] > 0

    def test_step12_adapter_missing_files(self, tmp_path: Path) -> None:
        adapter = Step12Adapter(tmp_path / "no.pt", tmp_path / "no.json", device="cpu")
        assert adapter.warnings

    def test_make_adapter_missing(self, tmp_path: Path) -> None:
        result = make_adapter(11, checkpoint=tmp_path / "no.pt")
        assert result is None

    def test_make_adapter_step11(self, tmp_path: Path) -> None:
        ckpt_path, data_path = _make_tiny_step11_ckpt(tmp_path)
        adapter = make_adapter(11, checkpoint=ckpt_path, data_path=data_path)
        assert adapter is not None
        assert adapter.name == "step11"

    def test_load_historical_step12(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "step12" / "results"
        results_dir.mkdir(parents=True)
        (results_dir / "pretrain.json").write_text(json.dumps({
            "best_val_loss": 2.5,
            "total_steps": 30,
            "records": [],
        }))
        rec = load_historical(12, tmp_path)
        assert rec.source == "historical"
        assert rec.step == 12
        assert rec.metrics.get("best_val_loss") == 2.5
        assert any("30-step CPU baseline" in w for w in rec.warnings)

    def test_load_historical_step13(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "step13" / "results"
        results_dir.mkdir(parents=True)
        (results_dir / "rm.json").write_text(json.dumps({
            "best_accuracy": 0.88,
            "epoch_metrics": [],
        }))
        (results_dir / "dpo.json").write_text(json.dumps({
            "total_steps": 120,
        }))
        rec = load_historical(13, tmp_path)
        assert rec.metrics.get("rm_best_accuracy") == 0.88

    def test_load_historical_step14(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "step14" / "results"
        results_dir.mkdir(parents=True)
        (results_dir / "ppo.json").write_text(json.dumps({
            "log_data": [{"step": 0, "mean_reward": 0.5,
                          "approx_kl": 0.01, "entropy": 3.0}],
            "total_steps": 1,
        }))
        ckpt_dir = tmp_path / "step14" / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "ppo.pt").write_bytes(b"fake")
        rec = load_historical(14, tmp_path)
        assert rec.metrics.get("ppo_final_mean_reward") == 0.5
        assert any("ppo.pt exists" in w for w in rec.warnings)

    def test_load_historical_step15(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "step15" / "results"
        results_dir.mkdir(parents=True)
        (results_dir / "benchmark.json").write_text(json.dumps({
            "fp32": {"ppl": 10.0, "storage_mb": 16.0},
            "ptq_int8": {"ppl": 10.1, "compression_ratio": 3.9},
        }))
        rec = load_historical(15, tmp_path)
        # 保留每种量化方法的独立结果；顶层 ppl 以 fp32 为基准
        assert rec.metrics.get("ppl") == 10.0
        assert rec.metrics["methods"]["ptq_int8"]["ppl"] == 10.1
        assert rec.metrics["methods"]["ptq_int8"]["compression_ratio"] == 3.9

    def test_build_record(self) -> None:
        rec = build_record(
            step=11, artifact="ckpt.pt", source="measured",
            device="cpu", tokenizer="simple", dataset="tasks",
            metrics={"ppl": 5.0}, dataset_hash="abc123",
        )
        assert rec.step == 11
        assert rec.source == "measured"
        assert rec.dataset_hash == "abc123"
        assert rec.timestamp != ""


# ---------------------------------------------------------------------------
# 5. EvalRecord tests
# ---------------------------------------------------------------------------

class TestEvalRecord:
    def test_to_dict(self) -> None:
        rec = EvalRecord(step=11, artifact="x.pt", source="measured",
                         device="cpu", tokenizer="t", dataset="d",
                         metrics={"ppl": 2.0})
        d = rec.to_dict()
        assert d["step"] == 11
        assert d["metrics"]["ppl"] == 2.0

    def test_to_json_roundtrip(self) -> None:
        rec = EvalRecord(step=12, artifact="y.pt", source="historical",
                         device="cpu", tokenizer="", dataset="h",
                         warnings=["w1"])
        json_str = rec.to_json()
        loaded = json.loads(json_str)
        assert loaded["step"] == 12
        assert loaded["warnings"] == ["w1"]


# ---------------------------------------------------------------------------
# Run entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
