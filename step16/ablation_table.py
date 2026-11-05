#!/usr/bin/env python3
"""Step 16 — Ablation table: read step12-15 results JSONs, normalize to markdown + JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json_safe(path: Path) -> dict | None:
    """Read a JSON file, returning None if missing or invalid."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def normalize_pretrain(data: dict) -> dict:
    """Normalize step12 pretrain.json → flat metric dict."""
    return {
        "best_val_loss": data.get("best_val_loss"),
        "total_steps": data.get("total_steps"),
        "records_count": len(data.get("records", [])),
    }


def normalize_dpo(data: dict) -> dict:
    return {
        "total_steps": data.get("total_steps"),
        "final_margin": data.get("final_margin"),
        "final_loss": data.get("final_loss"),
    }


def normalize_rm(data: dict) -> dict:
    return {
        "best_accuracy": data.get("best_accuracy"),
    }


def normalize_winrate(data: dict) -> dict:
    return {
        "policy_win_rate": data.get("policy_win_rate"),
        "baseline_win_rate": data.get("baseline_win_rate"),
    }


def normalize_ppo(data: dict) -> dict:
    log = data.get("log_data", [])
    if log:
        last = log[-1]
        return {
            "final_mean_reward": last.get("mean_reward"),
            "final_approx_kl": last.get("approx_kl"),
            "final_entropy": last.get("entropy"),
        }
    return {}


def normalize_grpo(data: dict) -> dict:
    log = data.get("log_data", [])
    if log:
        last = log[-1]
        return {
            "final_mean_reward": last.get("mean_reward"),
            "final_approx_kl": last.get("approx_kl"),
            "final_entropy": last.get("entropy"),
        }
    return {}


def normalize_benchmark(data: dict) -> dict:
    """Normalize step15 benchmark.json → dict with per-method metrics."""
    out: dict[str, Any] = {}
    for method in ("fp32", "ptq_int8", "gptq_lite", "qlora_nf4"):
        mdata = data.get(method, {})
        if mdata:
            out[f"{method}_ppl"] = mdata.get("ppl")
            out[f"{method}_storage_mb"] = mdata.get("storage_mb")
            out[f"{method}_compression_ratio"] = mdata.get("compression_ratio")
            out[f"{method}_ppl_delta"] = mdata.get("ppl_delta")
    return out


def build_ablation(root: Path) -> dict:
    """Build normalized ablation table from step12-15 results."""
    table: dict[str, dict] = {}

    # Step 12
    p12 = root / "step12" / "results" / "pretrain.json"
    d12 = read_json_safe(p12)
    if d12:
        table["step12"] = {"source": "historical", **normalize_pretrain(d12)}
    else:
        table["step12"] = {"source": "missing", "note": "pretrain.json not found"}

    # Step 13
    p13_rm = root / "step13" / "results" / "rm.json"
    p13_dpo = root / "step13" / "results" / "dpo.json"
    p13_wr = root / "step13" / "results" / "winrate.json"
    rm_d = read_json_safe(p13_rm)
    dpo_d = read_json_safe(p13_dpo)
    wr_d = read_json_safe(p13_wr)
    step13: dict[str, Any] = {"source": "historical"}
    if rm_d:
        step13.update(normalize_rm(rm_d))
    if dpo_d:
        step13.update(normalize_dpo(dpo_d))
    if wr_d:
        step13.update(normalize_winrate(wr_d))
    table["step13"] = step13

    # Step 14
    p14_ppo = root / "step14" / "results" / "ppo.json"
    p14_grpo = root / "step14" / "results" / "grpo.json"
    ppo_d = read_json_safe(p14_ppo)
    grpo_d = read_json_safe(p14_grpo)
    step14: dict[str, Any] = {"source": "historical"}
    if ppo_d:
        step14["ppo"] = normalize_ppo(ppo_d)
    if grpo_d:
        step14["grpo"] = normalize_grpo(grpo_d)
    if not ppo_d and not grpo_d:
        step14["note"] = "no results JSONs found"
    table["step14"] = step14

    # Step 15
    p15 = root / "step15" / "results" / "benchmark.json"
    d15 = read_json_safe(p15)
    if d15:
        table["step15"] = {"source": "historical", **normalize_benchmark(d15)}
    else:
        # Try individual files
        alt = {}
        for fname in ("ptq", "gptq", "qlora", "qat"):
            fp = root / "step15" / "results" / f"{fname}.json"
            fd = read_json_safe(fp)
            if fd:
                alt[fname] = fd
        if alt:
            table["step15"] = {"source": "historical (fallback)", "details": alt}
        else:
            table["step15"] = {"source": "missing", "note": "benchmark.json and fallbacks not found"}

    return table


def to_markdown(table: dict) -> str:
    """Convert ablation table to markdown."""
    lines = ["| Step | Source | Key Metrics |", "|---|---|---|"]
    for step_key in sorted(table.keys(), key=lambda x: int(x.replace("step", ""))):
        row = table[step_key]
        source = row.get("source", "?")
        # Flatten metrics into a string
        metrics_parts = []
        for k, v in sorted(row.items()):
            if k in ("source", "note"):
                continue
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if vv is not None:
                        metrics_parts.append(f"{kk}={vv}")
            elif v is not None:
                metrics_parts.append(f"{k}={v}")
        metrics_str = ", ".join(metrics_parts) if metrics_parts else "—"
        note = row.get("note", "")
        if note:
            metrics_str += f" ({note})"
        lines.append(f"| {step_key} | {source} | {metrics_str} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 16 Ablation Table Generator")
    parser.add_argument("--root", type=Path, default=Path(__file__).parent.parent,
                        help="Project root directory")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output path (default: step16/results/ablation.md + .json)")
    args = parser.parse_args()

    table = build_ablation(args.root)
    md = to_markdown(table)

    out = args.out or Path(__file__).parent / "results"
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "ablation.md"
    json_path = out / "ablation.json"

    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    print()
    print(md)


if __name__ == "__main__":
    main()
