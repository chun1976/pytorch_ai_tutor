#!/usr/bin/env python3
"""Step 23: expected windows for a run, so a result can be judged as plausible.

These numbers are *estimates*, not measurements, and the report says so. Their
job is to catch the failure modes that hide in a green run: silently falling
back to CPU, bf16 turning off on pre-Ampere cards, a truncated job, or a
quantisation that did not actually compress anything.

How the windows are derived
---------------------------
Compute per token is ≈ 6·N (forward + backward). The tiny preset is 3.1M
parameters, so one token costs ≈ 1.9e7 FLOP. Throughput is then peak FLOPS of
the device times a plausible MFU for a 3M-parameter model with batch 16–32
(2–10%, small matmuls are launch-bound), floored by the measured CPU baseline
of ~8.5k tok/s on an i7-11800H.
"""
from __future__ import annotations

# tiny measured from checkpoints/pretrain/latest.pt (3,423,488 params)
PARAMS = {"tiny": 3.42e6, "small": 7.4e6, "base": 15.9e6}
FLOPS_PER_PARAM_TOKEN = 6.0

# (low, high) tokens/second. Lower bounds are deliberately generous: a small
# model on a GPU is often overhead-bound, so "slow but correct" is still inside.
TIER_THROUGHPUT = {
    "cpu": (6000, 12000),          # measured locally at seq 128 / batch 8
    "t4": (40000, 200000),
    "v100": (60000, 300000),
    "a10": (100000, 600000),
    "a100": (200000, 1000000),
    "gpu": (40000, 600000),        # unknown CUDA device
}

# Four subprocess stages: python + torch import, tokenizer, checkpoint load.
OVERHEAD_S = (30, 120)

# A GPU run whose throughput is within noise of the CPU baseline did not really
# use the GPU (build falls back to CPU, bf16 disabled, model silently on CPU). This is a
# hard gate: it fails the run, it is not a "reference range".
CPU_BASELINE_TPS = 8500          # measured: i7-11800H, tiny, seq128/batch8
HARD_GATE_FACTOR = 5.0

# Facts measured in earlier chapters that a capstone run should reproduce.
QUANT_MIN_COMPRESSION = 3.0        # step15: int8 PTQ ≈ 3.9x
SERVE_P95_MAX_MS = 500.0           # step17: CPU p95 was ~32ms


def tier(device: str | None) -> str:
    name = (device or "").upper()
    if name in ("", "CPU"):
        return "cpu"
    for key in ("A100", "A10", "T4", "V100", "P100"):
        if key in name:
            return {"P100": "v100"}.get(key, key.lower())
    return "gpu"


def throughput_window(device: str | None) -> tuple[float, float]:
    return TIER_THROUGHPUT[tier(device)]


def hard_gate(device: str | None) -> float:
    """Below this throughput a "GPU" run is a CPU run wearing a costume."""
    if tier(device) == "cpu":
        return 0.0
    return CPU_BASELINE_TPS * HARD_GATE_FACTOR


def pretrain_tokens(config: dict) -> int:
    """Tokens the pretrain stage will actually consume."""
    cfg = config.get("pretrain", {})
    return int(cfg.get("steps", 0) * cfg.get("batch_size", 1) *
               cfg.get("seq_len", 1) * cfg.get("grad_accum", 1))


def expected_duration(config: dict, device: str | None) -> tuple[float, float]:
    tokens = pretrain_tokens(config)
    low_tps, high_tps = throughput_window(device)
    fastest = tokens / high_tps + OVERHEAD_S[0]
    slowest = tokens / low_tps + OVERHEAD_S[1]
    return round(fastest, 1), round(slowest, 1)


def expected_flops(config: dict, preset: str = "tiny") -> float:
    return pretrain_tokens(config) * FLOPS_PER_PARAM_TOKEN * PARAMS.get(preset, PARAMS["tiny"])


def verdict(value: float | None, low: float, high: float) -> str:
    if value is None:
        return "缺失"
    if value < low:
        return "偏低"
    if value > high:
        return "偏高"
    return "符合"


def rows(config: dict, device: str | None, measured: dict) -> list[dict]:
    """Build the measured-vs-expected table consumed by the report."""
    tokens = pretrain_tokens(config)
    fast, slow = expected_duration(config, device)
    low_tps, high_tps = throughput_window(device)
    preset = config.get("pretrain", {}).get("preset", "tiny")

    tps = measured.get("tokens_per_sec")
    duration = measured.get("duration_s")
    compression = measured.get("compression_ratio")
    p95 = measured.get("latency_p95_ms")

    def row(metric, expected, actual, note=""):
        if isinstance(expected, tuple):
            text = f"{expected[0]:,.0f} – {expected[1]:,.0f}"
        else:
            text = str(expected)
        deviation = ""
        if actual is not None and isinstance(expected, tuple) and actual:
            deviation = f"{(actual / expected[0] - 1) * 100:+.0f}% vs 下限"
        return {"metric": metric, "expected": text, "actual": actual,
                "deviation": deviation, "note": note}

    duration_verdict = verdict(duration, fast, slow)
    gate = hard_gate(device)
    effective_low = max(low_tps, gate)
    tps_verdict = verdict(tps, effective_low, high_tps)
    return [
        {"metric": "预训练吞吐 tok/s", "expected": f"{effective_low:,.0f} – {high_tps:,.0f}",
         "actual": round(tps, 1) if tps else None,
         "deviation": f"{tps / effective_low:.1f}x 下限" if tps else "",
         "verdict": tps_verdict,
         "note": f"设备档位 {tier(device)}"
                 + (f"，硬门 {gate:,.0f} = {HARD_GATE_FACTOR:.0f}× CPU 基线" if gate else "")},
        {"metric": "总耗时 s", "expected": f"{fast:,.0f} – {slow:,.0f}",
         "actual": round(duration, 1) if duration else None,
         "deviation": f"{duration / fast:.1f}x 下限" if duration else "",
         "verdict": duration_verdict,
         "note": f"{tokens:,} tokens × 6 × {PARAMS.get(preset, 0):.1e} FLOP"},
        {"metric": "int8 压缩比", "expected": f"≥ {QUANT_MIN_COMPRESSION:.1f}x",
         "actual": round(compression, 2) if compression else None, "deviation": "",
         "verdict": verdict(compression, QUANT_MIN_COMPRESSION, 1e9),
         "note": "step15 实测约 3.9x"},
        {"metric": "服务 p95 ms", "expected": f"≤ {SERVE_P95_MAX_MS:.0f}",
         "actual": round(p95, 1) if p95 else None, "deviation": "",
         "verdict": verdict(p95, 0.0, SERVE_P95_MAX_MS) if p95 else "缺失",
         "note": "进程内 TestClient 探针"},
    ]
