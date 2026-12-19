#!/usr/bin/env python3
"""#21 domain distillation: IMDb domain KD vs domain/general CE baselines.

Pre-registered in docs/research/domain-distillation.md; run once, do not tune.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import distill  # noqa: E402
from distill import (  # noqa: E402
    BPETokenizer,
    GPT,
    GPTConfig,
    build_student,
    load_ids,
)
from e2_retest_v2 import (  # noqa: E402
    eval_blocks,
    final_metrics,
    gate_metrics,
    paired_bootstrap,
    train_student,
)

ROOT = HERE.parent


# ---------------------------------------------------------------------------
# Pure helpers (tested without GPU)
# ---------------------------------------------------------------------------
def ppl_from_blocks(ce_by_seed: dict[int, list[float]]) -> float:
    values = [x for seed in sorted(ce_by_seed) for x in ce_by_seed[seed]]
    if not values:
        raise ValueError("empty CE blocks")
    return round(math.exp(sum(values) / len(values)), 3)


def pooled_ce_delta(base_by_seed: dict[int, list[float]],
                    other_by_seed: dict[int, list[float]],
                    rounds: int = 2000) -> dict:
    """Per-block pooled delta = other - base, averaged across seeds."""
    seeds = sorted(base_by_seed)
    if not seeds or seeds != sorted(other_by_seed):
        raise ValueError("seed keys must match")
    if any(len(base_by_seed[s]) != len(base_by_seed[seeds[0]]) for s in seeds) or \
       any(len(other_by_seed[s]) != len(base_by_seed[seeds[0]]) for s in seeds):
        raise ValueError("block counts must match")
    n = len(base_by_seed[seeds[0]])
    per_block = [
        sum(other_by_seed[s][i] - base_by_seed[s][i] for s in seeds) / len(seeds)
        for i in range(n)
    ]
    mean, low, high = paired_bootstrap(per_block, rounds=rounds)
    per_seed = {}
    for s in seeds:
        m, lo, hi = paired_bootstrap(
            [other_by_seed[s][i] - base_by_seed[s][i] for i in range(n)],
            rounds=rounds,
        )
        per_seed[str(s)] = {"mean": m, "ci95": [lo, hi]}
    return {"blocks": n, "mean": mean, "ci95": [low, high], "per_seed": per_seed}


def overall_verdict(gate_passed: bool, h1: dict, h2: dict) -> str:
    if not gate_passed:
        return "manipulation_failed"
    if h1.get("verdict") == "confirmed" and h2.get("verdict") == "confirmed":
        return "confirmed"
    return "not_confirmed"


def _load_teacher(checkpoint: Path, device: torch.device) -> tuple[GPT, dict]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    teacher = GPT(GPTConfig(**payload["config"]))
    teacher.load_state_dict(payload["model"])
    teacher.to(device).eval()
    meta = {
        "params": sum(p.numel() for p in teacher.parameters()),
        "config": payload.get("config", {}),
        "checkpoint": checkpoint.name,
    }
    return teacher, meta


def _train_teacher(args, device_name: str, out_dir: Path) -> tuple[Path, dict]:
    teacher_dir = out_dir / "teacher"
    results_dir = out_dir / "teacher_results"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    step12 = Path(args.step12_dir)
    cmd = [
        sys.executable, str(step12 / "train_pretrain.py"),
        "--preset", "small",
        "--max-steps", str(args.teacher_steps),
        "--batch-size", str(args.teacher_batch_size),
        "--grad-accum", "1",
        "--seq-len", str(args.teacher_seq_len),
        "--lr", str(args.teacher_lr),
        "--device", device_name,
        "--seed", str(args.teacher_seed),
        "--checkpoint-dir", str(teacher_dir),
        "--results-dir", str(results_dir),
        "--val-every", str(args.teacher_val_every),
        "--sample-every", "600",
    ]
    print("[teacher]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(step12), check=True)
    ckpt = teacher_dir / "best.pt"
    if not ckpt.exists():
        ckpt = teacher_dir / "latest.pt"
    meta = {}
    pretrain_json = results_dir / "pretrain.json"
    if pretrain_json.exists():
        raw = json.loads(pretrain_json.read_text(encoding="utf-8"))
        meta = {k: raw.get(k) for k in ("total_steps", "best_val_loss", "config") if k in raw}
    return ckpt, meta


def _save_failure(out_path: Path, payload: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="#21 domain distillation")
    parser.add_argument("--domain-train", required=True)
    parser.add_argument("--domain-dev", required=True)
    parser.add_argument("--domain-test", required=True)
    parser.add_argument("--general-train", required=True)
    parser.add_argument("--general-dev", required=True)
    parser.add_argument("--general-test", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--teacher", default=None,
                        help="existing teacher checkpoint (debug only; skips training)")
    parser.add_argument("--teacher-dir", default=None)
    parser.add_argument("--step12-dir", default=str(ROOT / "step12"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--dev-every", type=int, default=200)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--teacher-steps", type=int, default=1200)
    parser.add_argument("--teacher-batch-size", type=int, default=16)
    parser.add_argument("--teacher-seq-len", type=int, default=256)
    parser.add_argument("--teacher-lr", type=float, default=3e-4)
    parser.add_argument("--teacher-seed", type=int, default=42)
    parser.add_argument("--teacher-val-every", type=int, default=300)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device, device_name = torch.device("cuda"), "cuda"
    else:
        device, device_name = torch.device("cpu"), "cpu"

    out_path = Path(args.out)
    teacher_out = Path(args.teacher_dir) if args.teacher_dir else out_path.parent / "teacher"
    teacher_out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    tokenizer = BPETokenizer.load(args.tokenizer)
    vocab = len(tokenizer)
    domain_train_ids = load_ids(tokenizer, Path(args.domain_train))
    domain_dev_ids = load_ids(tokenizer, Path(args.domain_dev))
    general_train_ids = load_ids(tokenizer, Path(args.general_train))
    general_dev_ids = load_ids(tokenizer, Path(args.general_dev))
    print(f"[data] vocab={vocab} domain_train={len(domain_train_ids)} "
          f"domain_dev={len(domain_dev_ids)} general_train={len(general_train_ids)} "
          f"general_dev={len(general_dev_ids)}", flush=True)

    # Phase 1: domain CE baselines (3 seeds).
    domain_base: dict[int, GPT] = {}
    domain_base_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, None, domain_train_ids, steps=args.steps,
            batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
            alpha=1.0, temperature=args.temperature, seed=seed,
            device=device, dev_ids=domain_dev_ids, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        domain_base[seed] = model
        domain_base_curves[str(seed)] = curve
        print(f"[domain_base seed={seed}] domain_dev_ce={curve[-1]['dev_ce']:.4f}",
              flush=True)

    # Phase 2: domain teacher (train on domain train; dev selects best.pt).
    teacher_source = args.teacher or "trained"
    teacher_extra = {}
    if args.teacher:
        teacher_ckpt = Path(args.teacher)
    else:
        teacher_ckpt, teacher_extra = _train_teacher(args, device_name, teacher_out)
    teacher, teacher_meta = _load_teacher(teacher_ckpt, device)
    teacher_meta.update(teacher_extra)
    teacher_meta["source"] = teacher_source

    # Phase 3: effective-teacher gate on domain dev (domain test not read yet).
    domain_base_dev_ce = {
        seed: eval_blocks(model, domain_dev_ids, seq_len=args.seq_len,
                          batch_size=args.eval_batch_size, device=device)
        for seed, model in domain_base.items()
    }
    teacher_domain_dev_ce = eval_blocks(
        teacher, domain_dev_ids, seq_len=args.seq_len,
        batch_size=args.eval_batch_size, device=device,
    )
    gate = gate_metrics(teacher_domain_dev_ce, domain_base_dev_ce)
    print("[gate]", json.dumps(gate, ensure_ascii=False), flush=True)

    if not gate["passed"]:
        result = {
            "experiment": "#21-domain-distillation",
            "verdict": "manipulation_failed",
            "gate_passed": False,
            "gate": gate,
            "seeds": args.seeds,
            "steps": args.steps,
            "teacher": teacher_meta,
            "student_params": sum(p.numel() for p in domain_base[args.seeds[0]].parameters()),
            "blocks": {"domain_dev": len(teacher_domain_dev_ce)},
            "ppl": {
                "domain_dev_teacher": round(math.exp(
                    sum(teacher_domain_dev_ce) / len(teacher_domain_dev_ce)), 3),
                "domain_dev_base_mean": round(math.exp(
                    sum(sum(v) for v in domain_base_dev_ce.values())
                    / sum(len(v) for v in domain_base_dev_ce.values())), 3),
            },
            "dev_curves": {"domain_base": domain_base_curves},
            "seconds": round(time.perf_counter() - started, 1),
            "device": device_name,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save_failure(out_path, result)
        return

    # Gate passed: only now read/evaluate test splits.
    domain_test_ids = load_ids(tokenizer, Path(args.domain_test))
    general_test_ids = load_ids(tokenizer, Path(args.general_test))
    print(f"[test] domain_tokens={len(domain_test_ids)} "
          f"general_tokens={len(general_test_ids)} (unlocked after dev gate)",
          flush=True)

    domain_kd: dict[int, GPT] = {}
    domain_kd_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, teacher, domain_train_ids, steps=args.steps,
            batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
            alpha=args.alpha, temperature=args.temperature, seed=seed,
            device=device, dev_ids=domain_dev_ids, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        domain_kd[seed] = model
        domain_kd_curves[str(seed)] = curve
        print(f"[domain_kd seed={seed}] domain_dev_ce={curve[-1]['dev_ce']:.4f}",
              flush=True)

    general_base: dict[int, GPT] = {}
    general_base_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, None, general_train_ids, steps=args.steps,
            batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
            alpha=1.0, temperature=args.temperature, seed=seed,
            device=device, dev_ids=general_dev_ids, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        general_base[seed] = model
        general_base_curves[str(seed)] = curve
        print(f"[general_base seed={seed}] general_dev_ce={curve[-1]['dev_ce']:.4f}",
              flush=True)

    # Domain test: H1/H2 + diagnostics.
    def domain_eval(models: dict[int, GPT]) -> dict[int, list[float]]:
        return {
            seed: eval_blocks(model, domain_test_ids, seq_len=args.seq_len,
                              batch_size=args.eval_batch_size, device=device)
            for seed, model in models.items()
        }

    def general_eval(models: dict[int, GPT]) -> dict[int, list[float]]:
        return {
            seed: eval_blocks(model, general_test_ids, seq_len=args.seq_len,
                              batch_size=args.eval_batch_size, device=device)
            for seed, model in models.items()
        }

    d_base_test = domain_eval(domain_base)
    d_kd_test = domain_eval(domain_kd)
    d_general_test = domain_eval(general_base)
    teacher_domain_test = eval_blocks(
        teacher, domain_test_ids, seq_len=args.seq_len,
        batch_size=args.eval_batch_size, device=device,
    )

    g_general_test = general_eval(general_base)
    g_base_test = general_eval(domain_base)
    g_kd_test = general_eval(domain_kd)
    teacher_general_test = eval_blocks(
        teacher, general_test_ids, seq_len=args.seq_len,
        batch_size=args.eval_batch_size, device=device,
    )

    h1 = final_metrics(d_base_test, d_kd_test)
    h2 = final_metrics(d_general_test, d_kd_test)
    general_regression = {
        "domain_kd_minus_general_base": pooled_ce_delta(g_general_test, g_kd_test),
        "domain_base_minus_general_base": pooled_ce_delta(g_general_test, g_base_test),
    }
    verdict = overall_verdict(True, h1, h2)

    result = {
        "experiment": "#21-domain-distillation",
        "verdict": verdict,
        "gate_passed": True,
        "gate": gate,
        "seeds": args.seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "student_params": sum(p.numel() for p in domain_base[args.seeds[0]].parameters()),
        "teacher": teacher_meta,
        "blocks": {
            "domain_dev": len(teacher_domain_dev_ce),
            "domain_test": len(teacher_domain_test),
            "general_test": len(teacher_general_test),
        },
        "hypotheses": {"H1_domain_kd_vs_domain_base": h1,
                       "H2_domain_kd_vs_general_base": h2},
        "diagnostics": {"general_test_regression": general_regression},
        "ppl": {
            "domain_dev_teacher": round(math.exp(
                sum(teacher_domain_dev_ce) / len(teacher_domain_dev_ce)), 3),
            "domain_test": {
                "teacher": round(math.exp(
                    sum(teacher_domain_test) / len(teacher_domain_test)), 3),
                "domain_base": ppl_from_blocks(d_base_test),
                "domain_kd": ppl_from_blocks(d_kd_test),
                "general_base": ppl_from_blocks(d_general_test),
            },
            "general_test": {
                "teacher": round(math.exp(
                    sum(teacher_general_test) / len(teacher_general_test)), 3),
                "general_base": ppl_from_blocks(g_general_test),
                "domain_base": ppl_from_blocks(g_base_test),
                "domain_kd": ppl_from_blocks(g_kd_test),
            },
        },
        "dev_curves": {
            "domain_base": domain_base_curves,
            "domain_kd": domain_kd_curves,
            "general_base": general_base_curves,
        },
        "seconds": round(time.perf_counter() - started, 1),
        "device": device_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "H1": h1["verdict"], "H2": h2["verdict"],
        "ppl": result["ppl"],
        "seconds": result["seconds"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
