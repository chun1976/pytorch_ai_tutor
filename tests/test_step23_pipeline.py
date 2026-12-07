#!/usr/bin/env python3
"""Tests for Step 23: stage selection, resume/skip, dry-run, report tolerance.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step23_pipeline.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP23 = _PROJECT_ROOT / "step23"
if str(_STEP23) not in sys.path:
    sys.path.insert(0, str(_STEP23))

from pipeline import (  # noqa: E402
    HERE,
    STAGES,
    load_state,
    save_state,
    select_stages,
    should_skip,
    stage_eval,
    stage_extension,
    stage_pretrain,
    stage_sft,
)
from capstone_report import write_report  # noqa: E402


def test_select_stages_only_and_until():
    assert select_stages("quant", None) == ["quant"]
    assert select_stages(None, "sft") == ["prepare", "pretrain", "sft"]
    assert select_stages(None, None) == list(STAGES)


def test_should_skip_requires_state_and_file(tmp_path):
    state = {"completed": ["eval"]}
    assert should_skip("eval", state, tmp_path, force=False) is False   # no file
    (tmp_path / "eval.json").write_text("{}")
    assert should_skip("eval", state, tmp_path, force=False) is True
    assert should_skip("eval", state, tmp_path, force=True) is False
    assert should_skip("serve", state, tmp_path, force=False) is False
    # A different config invalidates the skip decision.
    assert should_skip("eval", state, tmp_path, force=False, config_changed=True) is False


def test_state_roundtrip(tmp_path):
    path = tmp_path / "state.json"
    save_state(path, {"completed": ["prepare"], "failed": None})
    assert load_state(path)["completed"] == ["prepare"]


def test_dry_run_stages_write_nothing(tmp_path):
    ctx = {"config": {"pretrain": {"preset": "tiny", "steps": 1, "batch_size": 2,
                                   "grad_accum": 1, "seq_len": 8},
                      "sft": {"max_seq_len": 8}, "device": "cpu", "seed": 0},
           "checkpoints": tmp_path / "ckpt", "results": tmp_path / "res",
           "python": sys.executable, "dry_run": True}
    assert stage_pretrain(ctx)["command"]["dry_run"] is True
    assert stage_eval(ctx)["dry_run"] is True
    assert stage_extension(ctx)["dry_run"] is True
    assert not (tmp_path / "ckpt").exists()
    assert not (tmp_path / "res").exists()


def test_report_marks_missing_stages(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    path = write_report(HERE, results)
    text = path.read_text(encoding="utf-8")
    assert "缺失" in text and "## 1. 阶段概览" in text


def test_report_renders_known_values(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    payload = {"stage": "quant", "seconds": 1.2, "device": "cpu",
               "ppl_fp32": 10.0, "ppl_int8": 10.1, "ppl_delta": 0.1,
               "compression_ratio": 3.5}
    (results / "quant.json").write_text(json.dumps(payload))
    (results / "extension.json").write_text(json.dumps({
        "rows": [{"seq_len": 128, "factor": 1.0, "raw": 9.9, "pi": 10.0}],
        "trained_len": 128}))
    (results / "state.json").write_text(json.dumps({"completed": ["quant", "extension"]}))
    text = write_report(HERE, results).read_text(encoding="utf-8")
    assert "10.10" in text and "3.50x" in text and "| 128 | 1.0 |" in text


# ---------------------------------------------------------------------------
# Handoff packaging
# ---------------------------------------------------------------------------
import hashlib  # noqa: E402

from collect_results import package, summary  # noqa: E402


def test_collect_results_summary_and_zip(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "quant.json").write_text(json.dumps({
        "stage": "quant", "seconds": 1.5, "device": "cuda",
        "ppl_fp32": 10.0, "ppl_int8": 10.1, "ppl_delta": 0.1,
        "compression_ratio": 3.5}))
    (results / "extension.json").write_text(json.dumps({
        "rows": [{"seq_len": 256, "factor": 2.0, "raw": 9.9, "pi": 9.8}],
        "trained_len": 128}))
    (results / "state.json").write_text(json.dumps({"completed": ["quant", "extension"]}))

    text = summary(results)
    assert "187" not in text and "10.00 → 10.10" in text.replace("10.0 → 10.1", "10.00 → 10.10")
    assert "| 256 | 9.9 | 9.8 |" in text

    archive = package(results, tmp_path / "handoff.zip")
    assert archive.exists()
    import zipfile
    with zipfile.ZipFile(archive) as handle:
        assert "summary.md" in handle.namelist()


# ---------------------------------------------------------------------------
# Token check (no network: presence / masking / exit code only)
# ---------------------------------------------------------------------------
from token_check import main as token_main, mask, report  # noqa: E402


def test_token_check_presence_only(monkeypatch, capsys):
    monkeypatch.setenv("MODELSCOPE_API_TOKEN", "ms-abcdefghijklmnop")
    monkeypatch.delenv("AISTUDIO_ACCESS_TOKEN", raising=False)

    assert report("MODELSCOPE_API_TOKEN") == "ms-abcdefghijklmnop"
    assert report("AISTUDIO_ACCESS_TOKEN") == ""

    out = capsys.readouterr().out
    assert "ms-a" in out and "abcdefghijklmnop" not in out      # secret masked
    assert "[missing] AISTUDIO_ACCESS_TOKEN" in out

    monkeypatch.setattr("sys.argv", ["token_check.py"])
    assert token_main() == 0                                    # one token present

    monkeypatch.delenv("MODELSCOPE_API_TOKEN")
    assert token_main() == 1                                    # nothing set


def test_mask():
    assert mask("") == "-"
    assert mask("ms-123456") == "ms-1\u2026******"


# ---------------------------------------------------------------------------
# Run recording (manifest + logs in the handoff zip)
# ---------------------------------------------------------------------------
from run_manifest import build as build_manifest  # noqa: E402


def test_run_manifest_platform_override(monkeypatch, tmp_path):
    monkeypatch.setenv("PLATFORM", "modelscope")
    config = tmp_path / "cloud.yaml"
    config.write_text("device: cuda\n")

    payload = build_manifest(str(config), "results/logs/x.log", "2026-12-06T00:00:00Z", 0)
    assert payload["platform"] == "modelscope"
    assert payload["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()[:16]
    assert set(payload) >= {"device", "torch", "cuda", "git_commit", "started", "exit_code"}


def test_handoff_zip_contains_manifest_and_logs(tmp_path):
    results = tmp_path / "results"
    (results / "logs").mkdir(parents=True)
    (results / "logs" / "modelscope_cloud_smoke_1.log").write_text("hello\n")
    (results / "environment.txt").write_text("torch==2.4.0\n")
    (results / "run_manifest.json").write_text(json.dumps({
        "platform": "modelscope", "device": "NVIDIA A10", "torch": "2.4.0",
        "cuda": "12.1", "vram_gb": 24.0, "git_commit": "abc1234",
        "git_dirty": False, "config": "configs/cloud_smoke.yaml",
        "config_sha256": "deadbeef", "exit_code": 0}))

    text = summary(results)
    assert "modelscope" in text and "NVIDIA A10" in text and "deadbeef" in text

    import zipfile
    archive = package(results, tmp_path / "h.zip")
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
    assert "results/run_manifest.json" in names
    assert "results/logs/modelscope_cloud_smoke_1.log" in names
    assert "results/environment.txt" in names


# ---------------------------------------------------------------------------
# GPU sampling + evidence section
# ---------------------------------------------------------------------------
from run_manifest import _gpu_stats  # noqa: E402


def test_gpu_stats_summarises_samples(tmp_path):
    csv = tmp_path / "gpu.csv"
    csv.write_text(
        "2026/12/06 10:00:00.000, 42, 1500, 24564, 55, 68.2\n"
        "2026/12/06 10:00:02.000, 88, 2310, 24564, 61, 92.5\n"
        "2026/12/06 10:00:04.000, [N/A], [N/A], 24564, 58, 70.0\n")
    stats = _gpu_stats(str(csv))
    assert stats["gpu_samples"] == 2
    assert stats["gpu_peak_mem_mb"] == 2310
    assert stats["gpu_peak_util"] == 88
    assert stats["gpu_avg_util"] == 65.0
    assert _gpu_stats("") == {}


def test_report_shows_evidence(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "run_manifest.json").write_text(json.dumps({
        "platform": "modelscope", "device": "NVIDIA A10", "vram_gb": 24.0,
        "capability": "8.6", "driver": "550.90", "torch": "2.4.0", "cuda": "12.1",
        "git_commit": "abc1234", "git_dirty": False,
        "config": "configs/cloud_smoke.yaml", "config_sha256": "deadbeef",
        "started": "2026-12-06T10:00:00Z", "finished": "2026-12-06T10:03:00Z",
        "exit_code": 0, "gpu_samples": 90, "gpu_peak_mem_mb": 2310,
        "gpu_peak_util": 88}))
    text = write_report(HERE, results).read_text(encoding="utf-8")
    assert "## 0. 运行证据" in text
    assert "NVIDIA A10" in text and "deadbeef" in text and "2310 MB" in text


# ---------------------------------------------------------------------------
# Expected windows (measurement sanity check)
# ---------------------------------------------------------------------------
from expectations import (  # noqa: E402
    expected_duration,
    pretrain_tokens,
    rows as expectation_rows,
    tier as device_tier,
    verdict,
)

CLOUD_SMOKE = {"pretrain": {"preset": "tiny", "steps": 400, "batch_size": 16,
                            "grad_accum": 2, "seq_len": 256}}


def test_tiers_and_tokens():
    assert device_tier("cpu") == "cpu"
    assert device_tier(None) == "cpu"
    assert device_tier("NVIDIA A10") == "a10"
    assert device_tier("NVIDIA A100-SXM4-80GB") == "a100"
    assert device_tier("Tesla T4") == "t4"
    assert device_tier("Tesla P100-PCIE-16GB") == "v100"
    assert device_tier("NVIDIA H100 80GB HBM3") == "gpu"
    assert pretrain_tokens(CLOUD_SMOKE) == 400 * 16 * 2 * 256


def test_expected_duration_shrinks_with_faster_device():
    cpu_low, _ = expected_duration(CLOUD_SMOKE, "cpu")
    a10_low, _ = expected_duration(CLOUD_SMOKE, "NVIDIA A10")
    a100_low, _ = expected_duration(CLOUD_SMOKE, "NVIDIA A100")
    assert cpu_low > a10_low > a100_low


def test_verdict():
    assert verdict(None, 1, 2) == "缺失"
    assert verdict(1.5, 1, 2) == "符合"
    assert verdict(0.5, 1, 2) == "偏低"
    assert verdict(3.0, 1, 2) == "偏高"


def test_expectation_rows_flag_a_cpu_fallback():
    # A GPU run that only reached CPU throughput must be flagged, not accepted.
    measured = {"tokens_per_sec": 8_500, "duration_s": 200,
                "compression_ratio": 3.9, "latency_p95_ms": 30}
    table = expectation_rows(CLOUD_SMOKE, "NVIDIA A10", measured)
    by_metric = {row["metric"]: row for row in table}
    assert by_metric["预训练吞吐 tok/s"]["verdict"] == "偏低"
    assert by_metric["int8 压缩比"]["verdict"] == "符合"
    assert by_metric["服务 p95 ms"]["verdict"] == "符合"


def test_report_renders_expected_vs_measured(tmp_path):
    results = tmp_path / "results"
    (results / "pretrain").mkdir(parents=True)
    (results / "run_manifest.json").write_text(json.dumps({
        "platform": "modelscope", "device": "NVIDIA A10", "config_summary": CLOUD_SMOKE,
        "started": "2026-12-06T10:00:00Z", "finished": "2026-12-06T10:02:00Z",
        "config_sha256": "deadbeef", "exit_code": 0}))
    (results / "pretrain" / "pretrain.json").write_text(json.dumps({"records": [
        {"step": 1, "train_loss": 7.0, "tokens_per_sec": 120_000},
        {"step": 2, "train_loss": 6.9, "tokens_per_sec": 130_000}]}))
    (results / "quant.json").write_text(json.dumps({"compression_ratio": 3.9}))
    (results / "serve.json").write_text(json.dumps({"latency_p95_ms": 30}))

    text = write_report(HERE, results).read_text(encoding="utf-8")
    assert "## 8. 实测 vs 预期" in text
    assert "130000" in text          # measured median, printed verbatim
    assert "全部指标落在预期窗口内" in text


def test_collect_results_reports_expected_verdicts(tmp_path):
    results = tmp_path / "results"
    (results / "pretrain").mkdir(parents=True)
    (results / "run_manifest.json").write_text(json.dumps({
        "platform": "modelscope", "device": "NVIDIA A10", "config_summary": CLOUD_SMOKE}))
    (results / "pretrain" / "pretrain.json").write_text(json.dumps({"records": [
        {"step": 1, "tokens_per_sec": 8_500}]}))     # CPU-rate: must be flagged
    (results / "quant.json").write_text(json.dumps({"compression_ratio": 3.9}))
    (results / "serve.json").write_text(json.dumps({"latency_p95_ms": 30}))

    text = summary(results)
    assert "预期核对" in text
    assert "预训练吞吐 tok/s 偏低" in text          # CPU fallback is visible in the summary
    assert "int8 压缩比 符合" in text


# ---------------------------------------------------------------------------
# Hard gate + measured history (expectations stay predictions)
# ---------------------------------------------------------------------------
from expectations import HARD_GATE_FACTOR, hard_gate  # noqa: E402
import history as measured_history  # noqa: E402
from run_manifest import _checkpoint_fingerprints  # noqa: E402


def test_hard_gate_rejects_cpu_rate_on_gpu():
    assert hard_gate("cpu") == 0.0
    assert hard_gate("NVIDIA A10") == expectations_cpu_baseline() * HARD_GATE_FACTOR

    measured = {"tokens_per_sec": 30_000}          # 3.5x CPU: not a real GPU run
    row = [r for r in expectation_rows(CLOUD_SMOKE, "NVIDIA A10", measured)
           if "吞吐" in r["metric"]][0]
    assert row["verdict"] == "偏低"

    fast = {"tokens_per_sec": 130_000}
    row = [r for r in expectation_rows(CLOUD_SMOKE, "NVIDIA A10", fast)
           if "吞吐" in r["metric"]][0]
    assert row["verdict"] == "符合"


def expectations_cpu_baseline() -> float:
    from expectations import CPU_BASELINE_TPS
    return CPU_BASELINE_TPS


def test_history_append_and_median(tmp_path):
    results = tmp_path / "results"
    (results / "pretrain").mkdir(parents=True)
    (results / "run_manifest.json").write_text(json.dumps({
        "platform": "modelscope", "device": "NVIDIA A10",
        "config_sha256": "aaa", "exit_code": 0,
        "started": "2026-12-06T10:00:00Z", "finished": "2026-12-06T10:02:00Z"}))
    (results / "pretrain" / "pretrain.json").write_text(json.dumps({"records": [
        {"step": 1, "tokens_per_sec": 120_000}]}))

    record = measured_history.append(results)
    assert record["tier"] == "a10" and record["tokens_per_sec"] == 120_000
    assert record["duration_s"] == 120.0

    # A second run the next day, then exclude the current (latest) one.
    manifest = json.loads((results / "run_manifest.json").read_text())
    manifest["finished"] = "2026-12-07T10:02:00Z"
    (results / "run_manifest.json").write_text(json.dumps(manifest))
    measured_history.append(results)

    value, count = measured_history.median(results, "tokens_per_sec", tier="a10",
                                           exclude_ts="2026-12-07T10:02:00Z")
    assert count == 1                                # only the previous run
    assert value == 120_000


def test_report_compares_against_history(tmp_path):
    results = tmp_path / "results"
    (results / "pretrain").mkdir(parents=True)
    manifest = {"platform": "modelscope", "device": "NVIDIA A10",
                "config_summary": CLOUD_SMOKE, "config_sha256": "deadbeef",
                "started": "2026-12-06T10:00:00Z", "finished": "2026-12-06T10:02:00Z",
                "exit_code": 0}
    (results / "run_manifest.json").write_text(json.dumps(manifest))
    (results / "pretrain" / "pretrain.json").write_text(json.dumps({"records": [
        {"step": 1, "tokens_per_sec": 120_000}]}))
    (results / "measured_history.jsonl").write_text(json.dumps({
        "ts": "2026-12-05T09:00:00Z", "platform": "modelscope", "device": "NVIDIA A10",
        "tier": "a10", "tokens_per_sec": 100_000, "duration_s": 150}) + "\n")

    text = write_report(HERE, results).read_text(encoding="utf-8")
    assert "同档位历史（不含本次）" in text
    assert "n=1" in text and "+20.0%" in text


def test_checkpoint_fingerprints_record_hash_and_size(tmp_path):
    (tmp_path / "pretrain").mkdir()
    (tmp_path / "pretrain" / "latest.pt").write_bytes(b"not-a-real-checkpoint")
    prints = _checkpoint_fingerprints(root=tmp_path)
    entry = prints["pretrain/latest.pt"]
    assert len(entry["sha256"]) == 16
    assert "mb" in entry and entry["mb"] >= 0
    assert "params" not in entry          # unreadable file: hash only, no crash


def test_stage_commands_honour_configured_results_dir(tmp_path):
    """A run pointed at another results dir must not write into step23/results."""
    ctx = {"config": {"pretrain": {"preset": "tiny", "steps": 1, "batch_size": 2,
                                   "grad_accum": 1, "seq_len": 8},
                      "sft": {"steps": 1, "batch_size": 1, "max_seq_len": 8},
                      "device": "cpu", "seed": 0},
           "checkpoints": tmp_path / "ckpt", "results": tmp_path / "elsewhere",
           "python": sys.executable, "dry_run": True}
    pretrain = stage_pretrain(ctx)["command"]["command"]
    sft = stage_sft(ctx)["command"]["command"]
    assert str(tmp_path / "elsewhere" / "pretrain") in pretrain
    assert str(tmp_path / "elsewhere" / "sft") in sft
    assert "step23/results" not in pretrain and "step23/results" not in sft


def test_summary_uses_manifest_duration(tmp_path):
    results = tmp_path / "results"
    (results / "pretrain").mkdir(parents=True)
    (results / "run_manifest.json").write_text(json.dumps({
        "platform": "modelscope", "device": "NVIDIA A10", "config_summary": CLOUD_SMOKE,
        "started": "2026-12-06T10:00:00Z", "finished": "2026-12-06T10:02:00Z"}))
    (results / "pretrain" / "pretrain.json").write_text(json.dumps({"records": [
        {"step": 1, "tokens_per_sec": 120_000}]}))
    text = summary(results)
    assert "总耗时 s 符合" in text      # 120s inside the A10 window


# ---------------------------------------------------------------------------
# Kaggle driver (metadata + kernel script must be portable)
# ---------------------------------------------------------------------------
KAGGLE_DIR = _STEP23 / "kaggle"


def test_kaggle_metadata_requests_gpu_internet_and_t4():
    meta = json.loads((KAGGLE_DIR / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_type"] == "script"
    assert meta["dataset_sources"] == ["__DATASET_ID__"]     # substituted by push.sh
    assert meta["id"] == "__KERNEL_ID__"


def test_kaggle_kernel_is_portable():
    text = (KAGGLE_DIR / "kernel.py").read_text()
    assert "/kaggle/input" in text and "/kaggle/working" in text
    assert "/mnt/" not in text and "/home/" not in text      # no machine-specific paths


def test_push_script_dry_run(tmp_path, monkeypatch):
    import subprocess
    env = {**__import__("os").environ, "KAGGLE_USERNAME": "demo"}
    proc = subprocess.run(["bash", str(KAGGLE_DIR / "push.sh"), "--dry-run"],
                          capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 0, proc.stderr[-500:]
    assert "kaggle datasets create" in proc.stdout
    assert "kaggle kernels push" in proc.stdout
    assert "would now poll demo/torch-ai-tutor-capstone" in proc.stdout


def test_manifest_uses_injected_commit(monkeypatch, tmp_path):
    """Containers have no .git; the kernel passes GIT_COMMIT instead."""
    import run_manifest as rm
    monkeypatch.setattr(rm, "_git", lambda *a: "")
    monkeypatch.setenv("GIT_COMMIT", "d19174e")
    payload = rm.build(str(tmp_path / "cfg.yaml"), "", "", 0)
    assert payload["git_commit"] == "d19174e"
