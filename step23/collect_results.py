#!/usr/bin/env python3
"""Step 23: package a run for handoff (zip + pasteable summary).

Use after running ``notebook_setup.sh`` inside a GPU notebook:

    python collect_results.py            # → results/handoff/step23_handoff.zip
    python collect_results.py --summary  # only print the summary

The zip contains report.md, state.json, every stage json, the pretrain curve,
the PTQ result, ``run_manifest.json`` and the run logs — enough to reproduce and
verify the numbers on another machine.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ("prepare", "pretrain", "sft", "quant", "eval", "serve", "extension")


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def summary(results: Path) -> str:
    stage = {name: _read(results / f"{name}.json") for name in STAGES}
    state = _read(results / "state.json")
    manifest = _read(results / "run_manifest.json")
    device = manifest.get("device") or next(
        (payload.get("device") for payload in stage.values() if payload), "?")
    platform = manifest.get("platform") or next(
        (payload.get("platform") for payload in stage.values() if payload), "?")

    lines = ["## Capstone 运行摘要", "",
             f"- platform: `{platform}`", f"- device: `{device}`"]
    if manifest:
        vram = manifest.get("vram_gb")
        lines.append(f"- torch {manifest.get('torch')} / cuda {manifest.get('cuda')} / "
                     f"vram {vram}GB" if vram else
                     f"- torch {manifest.get('torch')} / cuda {manifest.get('cuda')} / vram -")
        lines.append(f"- commit {manifest.get('git_commit')}"
                     f"{' (dirty)' if manifest.get('git_dirty') else ''}")
        lines.append(f"- config `{manifest.get('config')}` sha {manifest.get('config_sha256')}, "
                     f"exit {manifest.get('exit_code')}")
    if manifest.get("gpu_samples"):
        lines.append(f"- GPU: {manifest['gpu_samples']} samples, peak "
                     f"{manifest.get('gpu_peak_mem_mb')}MB / {manifest.get('gpu_peak_util')}% util")
    lines += [f"- completed: {', '.join(state.get('completed', [])) or '无'}", "",
              "| stage | seconds |", "|---|---|"]
    for name in STAGES:
        payload = stage[name]
        lines.append(f"| {name} | {payload.get('seconds', '-')} |")

    duration = None
    if manifest.get("started") and manifest.get("finished"):
        from datetime import datetime
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        try:
            duration = (datetime.strptime(manifest["finished"], fmt) -
                        datetime.strptime(manifest["started"], fmt)).total_seconds()
        except ValueError:
            duration = None

    config = manifest.get("config_summary") or {}
    if config.get("pretrain"):
        from expectations import rows as expected_rows
        pretrain = _read(results / "pretrain" / "pretrain.json")
        speeds = sorted(rec["tokens_per_sec"] for rec in pretrain.get("records", [])
                        if rec.get("tokens_per_sec"))
        measured = {
            "tokens_per_sec": speeds[len(speeds) // 2] if speeds else None,
            "duration_s": duration,
            "compression_ratio": (stage["quant"] or {}).get("compression_ratio"),
            "latency_p95_ms": (stage["serve"] or {}).get("latency_p95_ms"),
        }
        parts = [f"{row['metric']} {row['verdict']}"
                 for row in expected_rows(config, manifest.get("device"), measured)]
        lines.append("- 预期核对: " + " | ".join(parts))

    pretrain = _read(results / "pretrain" / "pretrain.json")
    speeds = [rec["tokens_per_sec"] for rec in pretrain.get("records", [])
              if rec.get("tokens_per_sec")]
    if speeds:
        speeds.sort()
        lines.append(f"- pretrain: {len(speeds)} steps, median {speeds[len(speeds) // 2]:.0f} tok/s")

    quant = stage["quant"]
    if quant:
        lines += ["", f"- quant: PPL {quant.get('ppl_fp32')} → {quant.get('ppl_int8')} "
                      f"(Δ {quant.get('ppl_delta')}), {quant.get('compression_ratio')}x"]
    evaluation = stage["eval"]
    if evaluation:
        lines.append(f"- eval: LM PPL {evaluation.get('lm_ppl')}")
    serve = stage["serve"]
    if serve:
        lines.append(f"- serve: p50 {serve.get('latency_p50_ms')}ms, "
                     f"p95 {serve.get('latency_p95_ms')}ms")
    rows = stage["extension"].get("rows") or []
    if rows:
        methods = [key for key in rows[0] if key not in ("seq_len", "factor")]
        lines += ["", "| seq_len | " + " | ".join(methods) + " |",
                  "|---|" + "---|" * len(methods)]
        for row in rows:
            lines.append(f"| {row['seq_len']} | " +
                         " | ".join(str(row.get(method, "-")) for method in methods) + " |")
    return "\n".join(lines)


def package(results: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    wanted = [results / "report.md", results / "state.json",
              results / "run_manifest.json", results / "measured_history.jsonl",
              results / "environment.txt",
              results / "pretrain" / "pretrain.json"]
    wanted += [results / f"{name}.json" for name in STAGES]
    if (results / "logs").is_dir():
        wanted += sorted((results / "logs").glob("*.log"))
        wanted += sorted((results / "logs").glob("*.csv"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in wanted:
            if path.exists():
                archive.write(path, path.relative_to(results.parent))
        archive.writestr("summary.md", summary(results) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="package capstone results for handoff")
    parser.add_argument("--results", default=str(HERE / "results"))
    parser.add_argument("--out", default=str(HERE / "results" / "handoff" / "step23_handoff.zip"))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    results = Path(args.results)
    print(summary(results))
    if not args.summary:
        path = package(results, Path(args.out))
        print(f"\nhandoff → {path} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
