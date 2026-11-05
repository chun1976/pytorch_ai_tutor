#!/usr/bin/env python3
"""Step 16 — Evaluation harness: load config, run adapters, compute metrics, write report."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Ensure step16 is importable
_PROJECT_ROOT = Path(__file__).parent.parent
_STEP16 = Path(__file__).parent
if str(_STEP16) not in sys.path:
    sys.path.insert(0, str(_STEP16))

from datasets import (  # noqa: E402
    Sample,
    load_ppl_samples,
    build_task_set,
    write_task_set,
    dataset_hash,
)
from metrics import (  # noqa: E402
    perplexity_from_nll,
    bits_per_char,
    exact_match,
    char_f1,
    rule_judge,
    bootstrap_ci,
)
from adapters import (  # noqa: E402
    EvalRecord,
    make_adapter,
    load_historical,
    build_record,
)
from contamination import ngram_overlap  # noqa: E402
from judge import JudgeClient  # noqa: E402
from report import write_report  # noqa: E402


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config(path: Path | str) -> dict:
    """Load YAML config, resolving relative paths against step16 dir."""
    p = Path(path)
    if not p.is_absolute():
        p = _STEP16 / p
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    # Resolve relative paths
    for key in ("alpaca_path", "train_text_path", "task_set_path"):
        if key in cfg and cfg[key]:
            cfg[key] = _resolve(cfg[key])
    for step_key in ("step11", "step12", "step13", "step14", "step15"):
        models_cfg = cfg.get("models", {}).get(step_key, {})
        for mkey in ("checkpoint", "tokenizer_path", "data_path"):
            if mkey in models_cfg and models_cfg[mkey]:
                models_cfg[mkey] = _resolve(models_cfg[mkey])
    return cfg


def _resolve(p: str) -> Path:
    """Resolve a path relative to step16 dir, then canonicalize."""
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return (_STEP16 / pp).resolve()


# ---------------------------------------------------------------------------
# PPL evaluation
# ---------------------------------------------------------------------------

def eval_ppl(
    adapter,
    samples: list[Sample],
    bootstrap_n: int = 1000,
    alpha: float = 0.05,
) -> dict:
    """Run PPL evaluation and compute per-sample stats for CI."""
    result = adapter.eval_ppl(samples)
    nll = result.get("nll", float("nan"))
    tokens = result.get("tokens", 0)
    chars = result.get("chars", 0)

    ppl = (
        math.exp(nll) if tokens > 0 and nll == nll and nll <= 50
        else float("inf") if tokens > 0 and nll > 50
        else float("nan")
    )
    # nll is average nats/token; BPC needs total nats = nll * tokens
    bpc = (nll * tokens) / math.log(2) / chars if chars > 0 and nll == nll else float("nan")

    out: dict[str, Any] = {
        "nll": nll,
        "tokens": tokens,
        "chars": chars,
        "ppl": ppl,
        "bpc": bpc,
    }

    # Try to compute per-sample losses for CI (if adapter supports it)
    per_sample_losses: list[float] = []
    if hasattr(adapter, "eval_ppl_with_losses"):
        sample_results = adapter.eval_ppl_with_losses(samples)
        per_sample_losses = [r.get("nll", 0.0) for r in sample_results if r.get("tokens", 0) > 0]

    if per_sample_losses:
        ci = bootstrap_ci(per_sample_losses, n=bootstrap_n, alpha=alpha)
        out["ppl_ci"] = {
            "mean": ppl,
            "lo": math.exp(ci["lo"]) if ci["lo"] <= 50 else float("inf"),
            "hi": math.exp(ci["hi"]) if ci["hi"] <= 50 else float("inf"),
            "unstable": ci.get("unstable", False),
        }
    elif tokens > 0:
        out["ppl_ci"] = None
        warnings.warn(
            "Adapter does not expose per-sample losses; PPL CI unavailable.",
            stacklevel=2,
        )

    return out


# ---------------------------------------------------------------------------
# Task evaluation
# ---------------------------------------------------------------------------

def eval_tasks(
    adapter,
    task_samples: list[Sample],
    judge: JudgeClient | None = None,
    max_new_tokens: int = 40,
) -> dict:
    """Run generation on task prompts and compute EM/F1/rule-judge scores."""
    prompts = [s.prompt for s in task_samples]
    refs = [s.reference for s in task_samples]

    outputs = adapter.generate(prompts, max_new_tokens=max_new_tokens)

    em = exact_match(outputs, refs)
    f1 = char_f1(outputs, refs)
    rule_scores = [rule_judge(p, o, r) for p, o, r in zip(prompts, outputs, refs)]
    avg_rule = sum(rule_scores) / len(rule_scores) if rule_scores else float("nan")

    out: dict[str, Any] = {
        "n": len(task_samples),
        "em": em,
        "char_f1": f1,
        "avg_rule_score": avg_rule,
        "outputs": outputs[:10],  # first 10 for inspection
    }

    # Pointwise judge scores
    if judge:
        scores = []
        reasons = []
        for p, o, r in zip(prompts, outputs, refs):
            res = judge.pointwise(p, o, r)
            scores.append(res["score"])
            reasons.append(res["reason"])
        out["judge_scores"] = scores
        out["judge_mean"] = sum(scores) / len(scores) if scores else float("nan")
        out["judge_ci"] = bootstrap_ci(scores) if len(scores) >= 2 else None
        out["judge_reasons"] = reasons[:5]

    return out


# ---------------------------------------------------------------------------
# Pairwise evaluation
# ---------------------------------------------------------------------------

def eval_pairwise(
    policy_adapter,
    baseline_adapter,
    task_samples: list[Sample],
    judge: JudgeClient,
    max_new_tokens: int = 40,
) -> dict:
    """Compare policy vs baseline using judge win-rate."""
    prompts = [s.prompt for s in task_samples]
    policy_outs = policy_adapter.generate(prompts, max_new_tokens=max_new_tokens)
    baseline_outs = baseline_adapter.generate(prompts, max_new_tokens=max_new_tokens)
    refs = [s.reference for s in task_samples]

    wins_a = 0
    wins_b = 0
    ties = 0
    inconsistent = 0
    results = []
    for p, a, b, r in zip(prompts, policy_outs, baseline_outs, refs):
        res = judge.pairwise(p, a, b, r)
        results.append(res)
        if res["winner"] == "A":
            wins_a += 1
        elif res["winner"] == "B":
            wins_b += 1
        else:
            ties += 1
        if not res["consistent"]:
            inconsistent += 1

    n = len(task_samples)
    return {
        "n": n,
        "policy_win_rate": wins_a / n if n else 0.0,
        "baseline_win_rate": wins_b / n if n else 0.0,
        "tie_rate": ties / n if n else 0.0,
        "inconsistent_rate": inconsistent / n if n else 0.0,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
    }


# ---------------------------------------------------------------------------
# Main harness
# ---------------------------------------------------------------------------

def run_harness(
    config_path: Path | str,
    steps: list[int] | None = None,
    limit: int = 50,
    tasks_mode: str = "ppl,tasks",
    judge_mode: str = "mock",
    device: str = "cpu",
    out_dir: Path | str | None = None,
    no_report: bool = False,
) -> dict:
    """Run the full evaluation harness and return summary dict."""
    cfg = load_config(config_path)

    # Resolve paths
    alpaca_path = cfg.get("alpaca_path", _STEP16.parent / "step11" / "data" / "alpaca_style.jsonl")
    train_text_path = cfg.get("train_text_path", _STEP16.parent / "step12" / "data" / "train.txt")
    task_set_path = cfg.get("task_set_path", _STEP16 / "data" / "tasks.jsonl")
    out_path = Path(out_dir) if out_dir else _STEP16 / "results"
    out_path.mkdir(parents=True, exist_ok=True)

    bootstrap_n = int(cfg.get("bootstrap", {}).get("n", 1000))
    alpha = float(cfg.get("bootstrap", {}).get("alpha", 0.05))

    # Determine steps to evaluate
    if steps is None:
        steps = sorted(cfg.get("steps", [11, 12, 13, 14, 15]))

    # Build / load task set
    tasks_mode_set = set(tasks_mode.split(","))
    task_samples: list[Sample] = []
    if "tasks" in tasks_mode_set:
        if not task_set_path.exists():
            task_samples = build_task_set()
            write_task_set(task_set_path, task_samples)
            print(f"[harness] built task set: {len(task_samples)} samples")
        else:
            task_samples = []
            with open(task_set_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        task_samples.append(Sample.from_jsonl_line(line))
            print(f"[harness] loaded task set: {len(task_samples)} samples")

    # Load PPL samples
    ppl_samples: list[Sample] = []
    if "ppl" in tasks_mode_set:
        ppl_samples = load_ppl_samples(alpaca_path, ratio=min(1.0, limit / max(len(build_task_set()) if task_samples else 100, 1)))
        if len(ppl_samples) > limit:
            ppl_samples = ppl_samples[:limit]
        print(f"[harness] PPL samples: {len(ppl_samples)}")

    dataset_h = dataset_hash(ppl_samples + task_samples) if (ppl_samples or task_samples) else ""

    # Setup judge
    judge_cfg = cfg.get("judge", {})
    judge_client: JudgeClient | None = None
    if judge_mode != "off":
        jm = judge_cfg.get("mode", judge_mode)
        judge_client = JudgeClient(
            mode=jm,
            base_url=judge_cfg.get("base_url", ""),
            model=judge_cfg.get("model", "mock-model"),
            api_key=judge_cfg.get("api_key"),
            cache_path=cfg.get("cache_path"),
        )
        print(f"[harness] judge: mode={jm}, model={judge_client.model}")

    # Contamination check
    contamination_cfg = cfg.get("contamination", {})
    contamination_result: dict | None = None
    if contamination_cfg and train_text_path.exists() and task_samples:
        ngram_n = int(contamination_cfg.get("ngram", 13))
        eval_texts = [s.prompt + " " + s.reference for s in task_samples]
        with open(train_text_path, "r", encoding="utf-8") as f:
            train_text = f.read()
        contamination_result = ngram_overlap(train_text, eval_texts, n=ngram_n)
        print(f"[harness] contamination: overlap_rate={contamination_result.get('overlap_rate', 0):.4f}")

    # Evaluate each step
    records: list[EvalRecord] = []
    warnings_list: list[str] = []
    judge_meta: dict = judge_client.meta() if judge_client else {}

    models_cfg = cfg.get("models", {})

    for step in steps:
        step_cfg = models_cfg.get(f"step{step}", {})
        mode = step_cfg.get("mode", "measured")
        ckpt_path = _resolve(step_cfg.get("checkpoint", "")) if step_cfg.get("checkpoint") else None
        tokenizer_path = _resolve(step_cfg.get("tokenizer_path", "")) if step_cfg.get("tokenizer_path") else None
        data_path = _resolve(step_cfg.get("data_path", "")) if step_cfg.get("data_path") else None

        print(f"\n[harness] === Step {step} (mode={mode}) ===")

        if mode == "historical":
            rec = load_historical(step, root=_STEP16.parent)
            rec.dataset = f"tasks+n={len(task_samples)}" if task_samples else "ppl+n={len(ppl_samples)}"
            rec.dataset_hash = dataset_h
            records.append(rec)
            warnings_list.extend(rec.warnings)
            print(f"  historical record: {rec.metrics}")
            continue

        # Measured mode: build adapter
        adapter = make_adapter(step, checkpoint=ckpt_path, data_path=data_path,
                               tokenizer_path=tokenizer_path, device=device)
        if adapter is None:
            warnings_list.append(
                f"step{step}: adapter not built (checkpoint missing); falling back to historical"
            )
            rec = load_historical(step, root=_STEP16.parent)
            rec.dataset = f"tasks+n={len(task_samples)}" if task_samples else "ppl+n={len(ppl_samples)}"
            rec.dataset_hash = dataset_h
            records.append(rec)
            continue

        artifact = str(ckpt_path) if ckpt_path else "unknown"
        step_warnings: list[str] = list(adapter.warnings)

        # PPL evaluation
        ppl_metrics: dict = {}
        if ppl_samples:
            ppl_result = eval_ppl(adapter, ppl_samples, bootstrap_n=bootstrap_n, alpha=alpha)
            ppl_metrics.update(ppl_result)
            print(f"  PPL: {ppl_result.get('ppl'):.3f}, BPC: {ppl_result.get('bpc', float('nan')):.4f}")

        # Task evaluation
        task_metrics: dict = {}
        if task_samples:
            task_result = eval_tasks(adapter, task_samples, judge=judge_client)
            task_metrics.update(task_result)
            print(f"  EM: {task_result.get('em'):.3f}, F1: {task_result.get('char_f1'):.3f}, "
                  f"rule: {task_result.get('avg_rule_score', float('nan')):.3f}")
            if judge_client and "judge_mean" in task_result:
                print(f"  Judge mean: {task_result['judge_mean']:.3f}")

        # Pairwise (steps 13/14)
        pairwise_metrics: dict = {}
        if step in (13, 14) and judge_client and mode == "measured":
            # Try to get baseline adapter (step11 latest for step13/14)
            base_cfg = models_cfg.get("step11", {})
            base_ckpt = _resolve(base_cfg.get("checkpoint", "")) if base_cfg.get("checkpoint") else None
            base_adapter = make_adapter(11, checkpoint=base_ckpt, data_path=data_path, device=device)
            if base_adapter:
                pw = eval_pairwise(adapter, base_adapter, task_samples, judge_client)
                pairwise_metrics.update(pw)
                print(f"  Win-rate: policy={pw.get('policy_win_rate', float('nan')):.3f}, "
                      f"baseline={pw.get('baseline_win_rate', float('nan')):.3f}")
            else:
                step_warnings.append("step13/14 pairwise: no baseline adapter available")

        all_metrics = {**ppl_metrics, **task_metrics, **pairwise_metrics}
        rec = build_record(
            step=step,
            artifact=str(ckpt_path) if ckpt_path else "unknown",
            source="measured",
            device=device,
            tokenizer=adapter.tokenizer_name,
            dataset=f"tasks+n={len(task_samples)},ppl+n={len(ppl_samples)}",
            metrics=all_metrics,
            warnings=step_warnings,
            config=step_cfg,
            dataset_hash=dataset_h,
        )
        records.append(rec)
        warnings_list.extend(step_warnings)

    # Build summary
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit": _git_commit(),
        "device": device,
        "steps_evaluated": steps,
        "dataset_hash": dataset_h,
        "n_ppl_samples": len(ppl_samples),
        "n_task_samples": len(task_samples),
        "judge_meta": judge_meta,
        "records": [r.to_dict() for r in records],
        "warnings": warnings_list,
    }
    if contamination_result:
        summary["contamination"] = contamination_result

    # Write summary
    summary_path = out_path / "summary.json"
    # Ensure all Path objects are serialized as strings recursively
    def _sanitize(obj):
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj
    summary = _sanitize(summary)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[harness] wrote {summary_path}")

    # Flush judge raw log
    if judge_client:
        judge_client.flush_raw(out_path / "judge_raw.jsonl")

    # Write report
    if not no_report:
        report_path = out_path / "report.md"
        write_report(summary, contamination_result, judge_meta, report_path)
        print(f"[harness] wrote {report_path}")

    return summary


# ---------------------------------------------------------------------------
# Git commit helper
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        import subprocess
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=_PROJECT_ROOT, timeout=5
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Step 16 Evaluation Harness")
    parser.add_argument("--config", type=Path, default=_STEP16 / "configs" / "default.yaml",
                        help="Path to YAML config (relative to step16 dir)")
    parser.add_argument("--steps", type=str, default=None,
                        help="Comma-separated step IDs, e.g. '11,12,13,14,15'")
    parser.add_argument("--limit", type=int, default=50,
                        help="Max PPL samples to evaluate")
    parser.add_argument("--tasks", type=str, default="ppl,tasks",
                        help="Comma-separated task types: 'ppl' and/or 'tasks'")
    parser.add_argument("--judge", type=str, default="mock",
                        choices=["off", "mock", "openai"],
                        help="Judge mode")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device to use")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output directory (default: step16/results)")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip report generation")
    args = parser.parse_args()

    steps = None
    if args.steps:
        steps = [int(s.strip()) for s in args.steps.split(",")]

    summary = run_harness(
        config_path=args.config,
        steps=steps,
        limit=args.limit,
        tasks_mode=args.tasks,
        judge_mode=args.judge,
        device=args.device,
        out_dir=args.out,
        no_report=args.no_report,
    )
    print("\n=== Summary ===")
    for rec in summary["records"]:
        ppl = rec["metrics"].get("ppl", float("nan"))
        em = rec["metrics"].get("em", float("nan"))
        print(f"  step{rec['step']} ({rec['source']}): PPL={ppl:.3f}, EM={em:.3f}")


if __name__ == "__main__":
    main()
