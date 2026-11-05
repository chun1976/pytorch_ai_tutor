#!/usr/bin/env python3
"""Step 16 — Report generator: writes results/report.md from summary JSON."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_report(
    summary: dict[str, Any],
    contamination: dict | None,
    judge_meta: dict[str, Any],
    out_path: Path | str,
) -> None:
    """Write a markdown evaluation report.

    Sections:
      1. Meta (commit, date, device, seed)
      2. Dataset (n, hash, leak note)
      3. Main table (per-step metrics)
      4. Judge section (mode, model, agreement, position bias, kappa)
      5. Contamination
      6. Warnings
      7. Reproduce commands
      8. Incomparability note (char vs BPE → BPC)
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def add(text: str = ""):
        lines.append(text)

    def h1(text: str):
        add(f"# {text}")
        add()

    def h2(text: str):
        add(f"## {text}")
        add()

    def h3(text: str):
        add(f"### {text}")
        add()

    def code(text: str):
        add(f"```")
        add(text)
        add(f"```")
        add()

    # ---- 1. Meta ----
    h1("评估报告")
    add(f"**生成时间**: {summary.get('timestamp', datetime.now(timezone.utc).isoformat())}")
    add(f"**Git commit**: `{summary.get('commit', 'unknown')}`")
    add(f"**运行设备**: {summary.get('device', 'unknown')}")
    add(f"**评估 steps**: {summary.get('steps_evaluated', [])}")
    add()

    # ---- 2. Dataset ----
    h2("数据集")
    add(f"- PPL 样本数: {summary.get('n_ppl_samples', 0)}")
    add(f"- 任务样本数: {summary.get('n_task_samples', 0)}")
    add(f"- 数据集哈希: `{summary.get('dataset_hash', 'n/a')}`")
    add()
    add("> **注意**: PPL 样本来自 `step11/data/alpaca_style.jsonl` 的最后 10% holdout，"
        "与训练集有部分重叠风险（见污染检测）。")
    add()

    # ---- 3. Main table ----
    h2("主要指标")
    records = summary.get("records", [])
    if not records:
        add("*无记录*")
    else:
        # Build table header
        headers = ["Step", "Source", "Tokenizer", "N", "PPL", "BPC", "EM", "F1", "Judge", "Win-Rate", "Notes"]
        add("| " + " | ".join(headers) + " |")
        add("| " + " | ".join(["---"] * len(headers)) + " |")

        for rec in records:
            step = rec.get("step", "?")
            source = rec.get("source", "?")
            tokenizer = rec.get("tokenizer", "?") or "—"
            metrics = rec.get("metrics", {})
            n_ppl = metrics.get("tokens", 0)
            ppl = metrics.get("ppl")
            bpc = metrics.get("bpc")
            em = metrics.get("em")
            f1 = metrics.get("char_f1")
            judge_mean = metrics.get("judge_mean")
            win_rate = metrics.get("policy_win_rate")

            ppl_s = f"{ppl:.3f}" if ppl is not None and not (isinstance(ppl, float) and ppl != ppl) else "—"
            bpc_s = f"{bpc:.4f}" if bpc is not None and not (isinstance(bpc, float) and bpc != bpc) else "—"
            em_s = f"{em:.3f}" if em is not None and em == em else "—"
            f1_s = f"{f1:.3f}" if f1 is not None and f1 == f1 else "—"
            j_s = f"{judge_mean:.2f}" if judge_mean is not None and judge_mean == judge_mean else "—"
            wr_s = f"{win_rate:.3f}" if win_rate is not None and win_rate == win_rate else "—"

            notes_parts = []
            ci = metrics.get("ppl_ci")
            if ci and isinstance(ci, dict) and ci.get("unstable"):
                notes_parts.append("CI不稳定(n<30)")
            warns = rec.get("warnings", [])
            if any("historical" in w.lower() or "fallback" in w.lower() for w in warns):
                notes_parts.append("历史数据")
            notes = "; ".join(notes_parts) or "—"

            add(f"| {step} | {source} | {tokenizer} | — | {ppl_s} | {bpc_s} | {em_s} | {f1_s} | {j_s} | {wr_s} | {notes} |")
        add()

        # ---- 3b. Quantization method detail (Step 15) ----
        for rec in records:
            methods = rec.get("metrics", {}).get("methods")
            if not methods:
                continue
            h3(f"Step {rec.get('step')} 量化方法明细")
            add("| 方法 | PPL | 存储(MB) | 压缩比 | PPL Δ | 速度(tok/s) |")
            add("| --- | --- | --- | --- | --- | --- |")
            for name, m in methods.items():
                def _n(v):
                    return f"{v:.4f}" if isinstance(v, (int, float)) and v == v else "—"
                add(f"| {name} | {_n(m.get('ppl'))} | {_n(m.get('storage_mb'))} | "
                    f"{_n(m.get('compression_ratio'))} | {_n(m.get('ppl_delta'))} | "
                    f"{_n(m.get('latency_tokens_per_sec'))} |")
            add()

    # ---- 4. Judge section ----
    h2("Judge 评估")
    add(f"- **模式**: {judge_meta.get('mode', 'n/a')}")
    add(f"- **模型**: {judge_meta.get('model', 'n/a')}")
    add(f"- **Base URL**: {judge_meta.get('base_url', 'n/a') or '本地'}")
    add(f"- **缓存命中**: {judge_meta.get('cache_hits', 0)}")
    add()
    add("> Mock 模式使用 `rule_judge` 启发式映射到 1-5 分；OpenAI 模式调用外部 API。")
    add("> 位置偏差通过 A/B 双向顺序检测；不一致 → Tie。")
    add()

    # ---- 5. Contamination ----
    h2("污染检测")
    if contamination:
        add(f"- N-gram 长度: {contamination.get('n', 13)}")
        add(f"- 重叠率: {contamination.get('overlap_rate', 0):.4f}")
        add(f"- 匹配样本数: {contamination.get('matched_samples', 0)}")
        add(f"- 最长公共子串: {contamination.get('max_common_len', 0)}")
        suspicious = contamination.get("suspicious", [])
        if suspicious:
            add("**可疑 n-gram 示例**:")
            for idx, ng in suspicious[:5]:
                add(f"  - sample[{idx}]: `{ng}`")
    else:
        add("*未运行或无可比训练文本*")
    add()

    # ---- 6. Warnings ----
    h2("警告")
    warns = summary.get("warnings", [])
    if warns:
        for w in warns:
            add(f"- ⚠️ {w}")
    else:
        add("*无警告*")
    add()

    # ---- 7. Reproduce ----
    h2("复现命令")
    cmd = (
        'CUDA_VISIBLE_DEVICES="" .env/bin/python step16/eval_harness.py '
        '--config step16/configs/default.yaml --steps 11,12,13,14,15 '
        '--limit 50 --judge mock --device cpu'
    )
    code(cmd)
    add()

    # ---- 8. Incomparability note ----
    h2("不可比性声明")
    add("> **重要**: Step 11/13/14 使用字符级 tokenizer (SimpleTokenizer)，"
        "Step 12 使用 BPE tokenizer。**PPL 不能跨 tokenizer 直接比较**；"
        "本报告同时给出 BPC（bits/char），可用于近似跨 tokenizer 比较；"
        "任务指标（EM / F1 / judge）在同一条评估集上可直接比较。")
    add("> 本报告中 SFT 类模型（Step 11/13/14）的 PPL 为 **completion-only**；"
        "Step 11 旧版 `evaluate.py` 的 PPL 包含 prompt 与 pad，数值不可与本报告直接对比。")
    add()

    # Write
    p.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--contamination", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/report.md"))
    args = parser.parse_args()

    with open(args.summary, "r", encoding="utf-8") as f:
        summary = json.load(f)
    contamination = None
    if args.contamination and args.contamination.exists():
        with open(args.contamination, "r", encoding="utf-8") as f:
            contamination = json.load(f)
    judge_meta = summary.get("judge_meta", {})
    write_report(summary, contamination, judge_meta, args.out)
    print(f"Wrote {args.out}")
