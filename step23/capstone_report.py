#!/usr/bin/env python3
"""Step 23: turn stage results into a reproducible report.md.

Every section is optional: a missing stage renders "缺失" instead of crashing,
so a partial run still produces a report that says exactly what is missing.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "缺失"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _stage_table(stages: list[str], results: dict[str, dict]) -> list[str]:
    lines = ["| 阶段 | 状态 | 耗时 s | CPU s | 开始 (UTC) | 设备 |",
             "|---|---|---|---|---|---|"]
    for name in stages:
        payload = results.get(name)
        if payload is None:
            lines.append(f"| {name} | 缺失 | - | - | - | - |")
            continue
        command = payload.get("command")
        cpu = command.get("cpu_seconds") if isinstance(command, dict) else None
        lines.append(f"| {name} | ok | {_fmt(payload.get('seconds'), 1)} | "
                     f"{_fmt(cpu, 1)} | {payload.get('started_at', '-')} | "
                     f"{payload.get('device', '-')} |")
    return lines


def _evidence(results_dir: Path) -> list[str]:
    """Facts that make the numbers auditable: where, on what, from which commit."""
    manifest = _read(results_dir / "run_manifest.json")
    if not manifest:
        return ["（缺失 run_manifest.json：未用 run_and_record.sh 运行，"
                "设备与版本无法核对）", ""]
    lines = ["| 项 | 值 |", "|---|---|",
             f"| 平台 | {manifest.get('platform', '?')} |",
             f"| 设备 | {manifest.get('device', '?')} |",
             f"| 显存 | {_fmt(manifest.get('vram_gb'), 1)} GB |",
             f"| 算力等级 | {manifest.get('capability', '?')} |",
             f"| 驱动 | {manifest.get('driver', '?')} |",
             f"| torch / cuda | {manifest.get('torch', '?')} / {manifest.get('cuda', '?')} |",
             f"| git commit | {manifest.get('git_commit', '?')}"
             f"{' (dirty)' if manifest.get('git_dirty') else ''} |",
             f"| config | `{manifest.get('config', '?')}` "
             f"sha {manifest.get('config_sha256', '?')} |",
             f"| 起止 (UTC) | {manifest.get('started', '?')} → {manifest.get('finished', '?')} |",
             f"| 退出码 | {manifest.get('exit_code', '?')} |"]
    if manifest.get("gpu_samples"):
        lines += [f"| GPU 采样 | {manifest['gpu_samples']} 次，"
                  f"峰值显存 {manifest.get('gpu_peak_mem_mb')} MB，"
                  f"峰值利用率 {manifest.get('gpu_peak_util')}% |"]
    return lines + [""]


def _pretrain_curve(pretrain_json: Path) -> list[str]:
    if not pretrain_json.exists():
        return ["（缺失 pretrain.json）"]
    payload = json.loads(pretrain_json.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    if not records:
        return ["（没有训练记录）"]
    lines = ["| step | train_loss | val_loss |", "|---|---|---|"]
    with_val = [record for record in records if record.get("val_loss") is not None]
    chosen = with_val if with_val else records
    step = max(1, len(chosen) // 10)
    for record in chosen[::step][:12]:
        lines.append(f"| {record.get('step')} | "
                     f"{_fmt(record.get('train_loss'), 4)} | "
                     f"{_fmt(record.get('val_loss'), 4)} |")
    return lines


def write_report(step23_dir: Path, results_dir: Path) -> Path:
    stages = ["prepare", "pretrain", "sft", "quant", "eval", "serve", "extension"]
    results = {name: _read(results_dir / f"{name}.json") for name in stages}
    state = _read(results_dir / "state.json") or {}

    lines = ["# Step 23 Capstone 报告", "",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"- 平台：{next((r.get('platform') for r in results.values() if r), '未知')}",
             f"- 设备：{next((r.get('device') for r in results.values() if r), '未知')}",
             f"- 已完成阶段：{', '.join(state.get('completed', [])) or '无'}",
             f"- 失败阶段：{(state.get('failed') or {}).get('stage', '无')}",
             ""]

    lines += ["## 0. 运行证据（设备 / 版本 / 提交）", "", *_evidence(results_dir), ""]
    lines += ["## 1. 阶段概览", "", *_stage_table(stages, results), ""]

    lines += ["## 2. 预训练曲线（step12）", ""]
    lines += _pretrain_curve(results_dir / "pretrain" / "pretrain.json")
    lines += [""]

    sft = results.get("sft") or {}
    lines += ["## 3. SFT", "",
              f"- checkpoint step：{_fmt(sft.get('step'))}",
              f"- val_loss：{_fmt(sft.get('val_loss'), 4)}", ""]

    quant = results.get("quant") or {}
    lines += ["## 4. 量化（int8 PTQ）", "",
              "| 指标 | 值 |", "|---|---|",
              f"| PPL fp32 | {_fmt(quant.get('ppl_fp32'), 4)} |",
              f"| PPL int8 | {_fmt(quant.get('ppl_int8'), 4)} |",
              f"| PPL 差 | {_fmt(quant.get('ppl_delta'), 4)} |",
              f"| 压缩比 | {_fmt(quant.get('compression_ratio'), 2)}x |", ""]

    evaluation = results.get("eval") or {}
    lines += ["## 5. 评估", "",
              f"- 口径：{evaluation.get('metric', '缺失')}",
              f"- LM PPL：{_fmt(evaluation.get('lm_ppl'), 4)}",
              f"- seq_len / batches：{_fmt(evaluation.get('seq_len'))} / "
              f"{_fmt(evaluation.get('batches'))}", ""]

    serve = results.get("serve") or {}
    lines += ["## 6. 服务探针（进程内 FastAPI TestClient）", "",
              f"- 请求数 / tokens：{_fmt(serve.get('requests'))} / {_fmt(serve.get('tokens'))}",
              f"- 延迟 p50 / p95：{_fmt(serve.get('latency_p50_ms'), 1)} / "
              f"{_fmt(serve.get('latency_p95_ms'), 1)} ms", ""]

    extension = results.get("extension") or {}
    lines += ["## 7. 扩展：长上下文 RoPE 对比（Step 19）", ""]
    rows = extension.get("rows") or []
    if rows:
        methods = [key for key in rows[0] if key not in ("seq_len", "factor")]
        header = "| seq_len | factor | " + " | ".join(methods) + " |"
        lines += [header, "|" + "---|" * (len(methods) + 2)]
        for row in rows:
            values = " | ".join(_fmt(row.get(method), 3) for method in methods)
            lines.append(f"| {row['seq_len']} | {row['factor']} | {values} |")
        lines += ["", "口径：普通 LM PPL（非 completion-only），同一权重只换 RoPE 表。"]
    else:
        lines.append("（缺失扩展结果）")
    lines += [""]

    lines += ["## 8. 复现", "", "```bash",
              "cd step23",
              "python pipeline.py --config configs/tiny.yaml --dry-run",
              "python pipeline.py --config configs/tiny.yaml",
              "python capstone_report.py --results results",
              "```", "",
              "## 9. 说明", "",
              "- 训练与指标均在 `step23/results/` 留痕；每个阶段可单独重跑（`--only`）。",
              "- `--resume` 语义：状态文件记录已完成阶段，资产存在时跳过；`--force` 强制重跑。",
              "- tiny 档位是 CPU smoke，指标不代表模型质量；cloud 档位用同一份代码。",
              ""]

    out = results_dir / "report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="generate capstone report")
    parser.add_argument("--results", default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()
    path = write_report(Path(__file__).resolve().parent, Path(args.results))
    print(f"report → {path}")


if __name__ == "__main__":
    main()
