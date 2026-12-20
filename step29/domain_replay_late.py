#!/usr/bin/env python3
"""#21d Late-Replay mixed domain distillation: 500 domain steps then 20% replay (10% total).

Pre-registered in docs/research/domain-distillation-replay.md; run once, do not tune.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import distill  # noqa: E402
from distill import BPETokenizer, build_student, kd_loss, load_ids  # noqa: E402
from domain_distill import _load_teacher, _train_teacher, ppl_from_blocks  # noqa: E402
from e2_retest_v2 import (  # noqa: E402
    eval_blocks,
    final_metrics,
    gate_metrics,
    paired_bootstrap,
    train_student,
)

ROOT = HERE.parent
REPLAY_EVERY = 5
REPLAY_START_STEP = 500


def is_replay_step(step: int) -> bool:
    return step > REPLAY_START_STEP and step % REPLAY_EVERY == 0


def schedule_counts(steps: int) -> dict:
    general = sum(1 for step in range(1, steps + 1) if is_replay_step(step))
    return {"domain_batches": steps - general, "general_batches": general,
            "replay_every": REPLAY_EVERY, "replay_start_step": REPLAY_START_STEP}


def _sample_batch(data: torch.Tensor, rng: random.Random, batch: int, seq: int):
    starts = [rng.randrange(0, max(1, len(data) - seq - 1)) for _ in range(batch)]
    return torch.stack([data[s:s + seq + 1] for s in starts])


def train_replay_student(model, teacher, domain_train_ids: torch.Tensor,
                         general_train_ids: torch.Tensor, *,
                         steps: int, batch_size: int, seq_len: int, lr: float,
                         alpha: float, temperature: float, seed: int,
                         device: torch.device,
                         domain_dev_ids: torch.Tensor,
                         general_dev_ids: torch.Tensor,
                         dev_every: int = 200,
                         eval_batch_size: int = 32) -> list[dict]:
    """Late-Replay: first 500 steps domain KD, then 20% general CE replay (10% total)."""
    domain_rng = random.Random(seed)
    general_rng = random.Random(seed + 10000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    teacher.eval()
    model.train()
    curve: list[dict] = []
    for step in range(1, steps + 1):
        if is_replay_step(step):
            chunk = _sample_batch(general_train_ids, general_rng, batch_size, seq_len)
            inputs = chunk.to(device)
            out = model(inputs, labels=inputs)
            loss = out["loss"]                       # replay general: CE only
        else:
            chunk = _sample_batch(domain_train_ids, domain_rng, batch_size, seq_len)
            inputs = chunk.to(device)
            out = model(inputs, labels=inputs)
            with torch.no_grad():
                t_logits = teacher(inputs)["logits"]
            kl = kd_loss(out["logits"][:, :-1], t_logits[:, :-1], temperature)
            loss = alpha * out["loss"] + (1.0 - alpha) * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % dev_every == 0 or step == steps:
            d_ce = eval_blocks(model, domain_dev_ids, seq_len=seq_len,
                               batch_size=eval_batch_size, device=device)
            g_ce = eval_blocks(model, general_dev_ids, seq_len=seq_len,
                               batch_size=eval_batch_size, device=device)
            d_mean = sum(d_ce) / len(d_ce)
            g_mean = sum(g_ce) / len(g_ce)
            curve.append({
                "step": step,
                "domain_dev": {"blocks": len(d_ce), "ce": round(d_mean, 6),
                               "ppl": round(math.exp(d_mean), 3)},
                "general_dev": {"blocks": len(g_ce), "ce": round(g_mean, 6),
                                "ppl": round(math.exp(g_mean), 3)},
            })
            model.train()
    return curve


def mean_ce(ce_by_seed: dict[int, list[float]]) -> float:
    values = [x for seed in sorted(ce_by_seed) for x in ce_by_seed[seed]]
    if not values:
        raise ValueError("empty CE blocks")
    return sum(values) / len(values)


def summarize_replay(test_blocks: dict[str, dict[str, dict[int, list[float]]]],
                     gate_result: dict, rounds: int = 2000) -> dict:
    """Pure #21b analysis: benefit, retention, reference and verdict."""
    arms = ("domain_base", "domain_kd", "replay_kd", "general_base")
    splits = ("domain_test", "general_test")
    for arm in arms:
        for split in splits:
            if arm not in test_blocks or split not in test_blocks[arm]:
                raise ValueError(f"missing blocks: {arm}/{split}")

    def _fm(base_arm: str, other_arm: str, split: str) -> dict:
        return final_metrics(test_blocks[base_arm][split],
                             test_blocks[other_arm][split], rounds=rounds)

    m = {
        arm: {split: mean_ce(test_blocks[arm][split]) for split in splits}
        for arm in arms
    }
    gap_domain = m["domain_kd"]["general_test"] - m["general_base"]["general_test"]
    gap_replay = m["replay_kd"]["general_test"] - m["general_base"]["general_test"]
    gap_reduction = round(1.0 - gap_replay / gap_domain, 6) if gap_domain > 0 else None

    benefit_delta = _fm("domain_kd", "replay_kd", "general_test")
    benefit_ci = benefit_delta["mean_seed_delta_ce_minus_base"]["ci95"]
    benefit_passed = bool(
        benefit_ci[1] < 0 and benefit_delta["all_seeds_better"]
        and gap_domain > 0 and gap_replay <= 0.5 * gap_domain
    )
    benefit_refuted = bool(benefit_ci[0] > 0)

    retention_delta = _fm("domain_base", "replay_kd", "domain_test")
    retention_ci = retention_delta["mean_seed_delta_ce_minus_base"]["ci95"]
    h1_control_delta = _fm("domain_base", "domain_kd", "domain_test")
    delta_replay_vs_base = m["replay_kd"]["domain_test"] - m["domain_base"]["domain_test"]
    delta_h1_control = m["domain_kd"]["domain_test"] - m["domain_base"]["domain_test"]
    retention_passed = bool(
        retention_ci[1] < 0 and retention_delta["all_seeds_better"]
        and delta_h1_control < 0
        and delta_replay_vs_base <= 0.8 * delta_h1_control
    )

    if not gate_result.get("passed", False):
        verdict = "manipulation_failed"
    elif benefit_passed and retention_passed:
        verdict = "confirmed"
    elif benefit_passed and not retention_passed:
        verdict = "partial"
    elif benefit_refuted:
        verdict = "refuted"
    else:
        verdict = "not_confirmed"

    pp = {
        split: {
            arm: round(math.exp(m[arm][split]), 3)
            for arm in arms
        }
        for split in splits
    }
    return {
        "verdict": verdict,
        "benefit": {
            "metric": "general_test: replay_kd - domain_kd",
            "passed": benefit_passed,
            "delta": benefit_delta["mean_seed_delta_ce_minus_base"],
            "per_seed": benefit_delta["per_seed"],
            "all_seeds_better": benefit_delta["all_seeds_better"],
            "gap_domain": round(gap_domain, 6),
            "gap_replay": round(gap_replay, 6),
            "gap_reduction": gap_reduction,
        },
        "retention": {
            "metric": "domain_test: replay_kd - domain_base",
            "passed": retention_passed,
            "delta": retention_delta["mean_seed_delta_ce_minus_base"],
            "per_seed": retention_delta["per_seed"],
            "all_seeds_better": retention_delta["all_seeds_better"],
            "delta_replay_vs_base": round(delta_replay_vs_base, 6),
            "delta_h1_control": round(delta_h1_control, 6),
        },
        "reference": {
            "h1_control_domain_kd_vs_domain_base": h1_control_delta,
            "h2_replay_vs_general_base": _fm("general_base", "replay_kd", "domain_test"),
        },
        "arm_mean_ce": {
            "domain_test": {arm: round(m[arm]["domain_test"], 6) for arm in arms},
            "general_test": {arm: round(m[arm]["general_test"], 6) for arm in arms},
        },
        "ppl": pp,
        "definitions": {
            "benefit_rule": "ci_high < 0, all seeds < 0, gap_replay <= 0.5*gap_domain",
            "retention_rule": "ci_high < 0, all seeds < 0, delta_replay <= 0.8*delta_h1_control",
        },
    }


def _save_student_checkpoint(model, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"file": path.name, "sha256": digest, "bytes": path.stat().st_size}


def _save_blocks(path: Path | None, arrays: dict[str, list[float]]) -> dict:
    if path is None:
        return {}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.float64)
                                 for k, v in arrays.items()})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"file": path.name, "sha256": digest, "arrays": len(arrays)}


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="#21b replay domain distillation")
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
    parser.add_argument("--blocks-out", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    args = parser.parse_args()

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device, device_name = torch.device("cuda"), "cuda"
    else:
        device, device_name = torch.device("cpu"), "cpu"

    out_path = Path(args.out)
    blocks_out = Path(args.blocks_out) if args.blocks_out else \
        out_path.with_name("domain_replay_late_blocks.npz")
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else \
        out_path.parent / "checkpoints_replay_late"
    teacher_out = Path(args.teacher_dir) if args.teacher_dir else out_path.parent / "teacher"
    teacher_out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    tokenizer = BPETokenizer.load(args.tokenizer)
    vocab = len(tokenizer)
    d_train = load_ids(tokenizer, Path(args.domain_train))
    d_dev = load_ids(tokenizer, Path(args.domain_dev))
    g_train = load_ids(tokenizer, Path(args.general_train))
    g_dev = load_ids(tokenizer, Path(args.general_dev))
    print(f"[data] vocab={vocab} d_train={len(d_train)} d_dev={len(d_dev)} "
          f"g_train={len(g_train)} g_dev={len(g_dev)}", flush=True)

    # Phase 1: domain_base (3 seeds).
    domain_base: dict[int, object] = {}
    domain_base_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, None, d_train, steps=args.steps, batch_size=args.batch_size,
            seq_len=args.seq_len, lr=args.lr, alpha=1.0,
            temperature=args.temperature, seed=seed, device=device,
            dev_ids=d_dev, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        domain_base[seed] = model
        domain_base_curves[str(seed)] = curve
        print(f"[domain_base seed={seed}] dev_ce={curve[-1]['dev_ce']:.4f}", flush=True)

    # Phase 2: domain teacher.
    teacher_source = args.teacher or "trained"
    teacher_extra = {}
    if args.teacher:
        teacher_ckpt = Path(args.teacher)
    else:
        teacher_ckpt, teacher_extra = _train_teacher(args, device_name, teacher_out)
    teacher, teacher_meta = _load_teacher(teacher_ckpt, device)
    teacher_meta.update(teacher_extra)
    teacher_meta["source"] = teacher_source

    # Phase 3: effective-teacher gate on domain dev (test not read yet).
    domain_base_dev_ce = {
        seed: eval_blocks(model, d_dev, seq_len=args.seq_len,
                          batch_size=args.eval_batch_size, device=device)
        for seed, model in domain_base.items()
    }
    teacher_domain_dev_ce = eval_blocks(
        teacher, d_dev, seq_len=args.seq_len,
        batch_size=args.eval_batch_size, device=device,
    )
    gate = gate_metrics(teacher_domain_dev_ce, domain_base_dev_ce)
    print("[gate]", json.dumps(gate, ensure_ascii=False), flush=True)

    if not gate["passed"]:
        blocks_info = _save_blocks(blocks_out, {
            "gate/teacher/domain_dev": teacher_domain_dev_ce,
            **{f"gate/domain_base/seed{s}/domain_dev": v
               for s, v in domain_base_dev_ce.items()},
        })
        result = {
            "experiment": "#21d-domain-distillation-replay-late",
            "verdict": "manipulation_failed",
            "gate_passed": False,
            "gate": gate,
            "seeds": args.seeds,
            "steps": args.steps,
            "teacher": teacher_meta,
            "blocks": {"domain_dev": len(teacher_domain_dev_ce)},
            "blocks_file": blocks_info,
            "dev_curves": {"domain_base": domain_base_curves},
            "replay_schedule": schedule_counts(args.steps),
            "seconds": round(time.perf_counter() - started, 1),
            "device": device_name,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save_json(out_path, result)
        print(json.dumps({"verdict": result["verdict"], "gate": gate},
                         ensure_ascii=False, indent=2), flush=True)
        return

    # Gate passed: unlock tests and train remaining arms.
    d_test = load_ids(tokenizer, Path(args.domain_test))
    g_test = load_ids(tokenizer, Path(args.general_test))
    print(f"[test] domain_tokens={len(d_test)} general_tokens={len(g_test)} "
          "(unlocked after dev gate)", flush=True)

    domain_kd: dict[int, object] = {}
    domain_kd_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, teacher, d_train, steps=args.steps, batch_size=args.batch_size,
            seq_len=args.seq_len, lr=args.lr, alpha=args.alpha,
            temperature=args.temperature, seed=seed, device=device,
            dev_ids=d_dev, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        domain_kd[seed] = model
        domain_kd_curves[str(seed)] = curve
        print(f"[domain_kd seed={seed}] dev_ce={curve[-1]['dev_ce']:.4f}", flush=True)

    replay_kd: dict[int, object] = {}
    replay_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_replay_student(
            model, teacher, d_train, g_train, steps=args.steps,
            batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
            alpha=args.alpha, temperature=args.temperature, seed=seed,
            device=device, domain_dev_ids=d_dev, general_dev_ids=g_dev,
            dev_every=args.dev_every, eval_batch_size=args.eval_batch_size,
        )
        replay_kd[seed] = model
        replay_curves[str(seed)] = curve
        print(f"[replay_kd seed={seed}] domain_dev_ce={curve[-1]['domain_dev']['ce']:.4f} "
              f"general_dev_ce={curve[-1]['general_dev']['ce']:.4f}", flush=True)

    general_base: dict[int, object] = {}
    general_base_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, None, g_train, steps=args.steps, batch_size=args.batch_size,
            seq_len=args.seq_len, lr=args.lr, alpha=1.0,
            temperature=args.temperature, seed=seed, device=device,
            dev_ids=g_dev, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        general_base[seed] = model
        general_base_curves[str(seed)] = curve
        print(f"[general_base seed={seed}] general_dev_ce={curve[-1]['dev_ce']:.4f}",
              flush=True)

    arm_models = {
        "domain_base": domain_base,
        "domain_kd": domain_kd,
        "replay_kd": replay_kd,
        "general_base": general_base,
    }

    def eval_set(models: dict[int, object], ids: torch.Tensor) -> dict[int, list[float]]:
        return {
            seed: eval_blocks(model, ids, seq_len=args.seq_len,
                              batch_size=args.eval_batch_size, device=device)
            for seed, model in models.items()
        }

    test_blocks: dict[str, dict[str, dict[int, list[float]]]] = {
        arm: {
            "domain_test": eval_set(models, d_test),
            "general_test": eval_set(models, g_test),
        }
        for arm, models in arm_models.items()
    }
    teacher_domain_test = eval_blocks(
        teacher, d_test, seq_len=args.seq_len,
        batch_size=args.eval_batch_size, device=device,
    )
    teacher_general_test = eval_blocks(
        teacher, g_test, seq_len=args.seq_len,
        batch_size=args.eval_batch_size, device=device,
    )

    summary = summarize_replay(test_blocks, gate)
    pp = {
        "domain_dev_teacher": round(math.exp(
            sum(teacher_domain_dev_ce) / len(teacher_domain_dev_ce)), 3),
        "domain_test": {
            "teacher": round(math.exp(
                sum(teacher_domain_test) / len(teacher_domain_test)), 3),
            **{arm: ppl_from_blocks(test_blocks[arm]["domain_test"])
               for arm in arm_models},
        },
        "general_test": {
            "teacher": round(math.exp(
                sum(teacher_general_test) / len(teacher_general_test)), 3),
            **{arm: ppl_from_blocks(test_blocks[arm]["general_test"])
               for arm in arm_models},
        },
    }

    blocks_arrays: dict[str, list[float]] = {
        "gate/teacher/domain_dev": teacher_domain_dev_ce,
        **{f"gate/domain_base/seed{s}/domain_dev": v
           for s, v in domain_base_dev_ce.items()},
        "test/teacher/domain_test": teacher_domain_test,
        "test/teacher/general_test": teacher_general_test,
    }
    for arm in arm_models:
        for split in ("domain_test", "general_test"):
            for seed, values in test_blocks[arm][split].items():
                blocks_arrays[f"test/{arm}/seed{seed}/{split}"] = values
    blocks_info = _save_blocks(blocks_out, blocks_arrays)

    checkpoints: dict[str, dict] = {}
    for arm, models in arm_models.items():
        for seed, model in models.items():
            rel = f"{arm}/seed{seed}.pt"
            info = _save_student_checkpoint(model, ckpt_dir / rel)
            info["path"] = rel
            checkpoints[f"{arm}/seed{seed}"] = info
    teacher_ckpt_dir = ckpt_dir / "teacher"
    teacher_ckpt_dir.mkdir(parents=True, exist_ok=True)
    teacher_copy = teacher_ckpt_dir / f"seed{args.teacher_seed}_{teacher_ckpt.name}"
    if teacher_ckpt.resolve() != teacher_copy.resolve():
        shutil.copy2(teacher_ckpt, teacher_copy)
    checkpoints["teacher"] = {
        "path": f"teacher/{teacher_copy.name}",
        "file": teacher_copy.name,
        "sha256": hashlib.sha256(teacher_copy.read_bytes()).hexdigest(),
        "bytes": teacher_copy.stat().st_size,
    }

    result = {
        "experiment": "#21d-domain-distillation-replay-late",
        "verdict": summary["verdict"],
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
        "benefit": summary["benefit"],
        "retention": summary["retention"],
        "reference": summary["reference"],
        "arm_mean_ce": summary["arm_mean_ce"],
        "ppl": pp,
        "blocks_file": blocks_info,
        "checkpoints": checkpoints,
        "replay_schedule": {
            **schedule_counts(args.steps),
            "domain_rng": "Random(seed)",
            "general_rng": "Random(seed+10000)",
            "general_loss": "CE only",
            "phase1": "steps 1..500 domain KD only",
            "phase2": "steps 501..1000: 20% general CE replay (step % 5 == 0)",
        },
        "dev_curves": {
            "domain_base": domain_base_curves,
            "domain_kd": domain_kd_curves,
            "replay_kd": replay_curves,
            "general_base": general_base_curves,
        },
        "seconds": round(time.perf_counter() - started, 1),
        "device": device_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_json(out_path, result)
    print(json.dumps({
        "verdict": result["verdict"],
        "benefit": result["benefit"]["delta"], "benefit_passed": result["benefit"]["passed"],
        "retention": result["retention"]["delta"], "retention_passed": result["retention"]["passed"],
        "gap_domain": result["benefit"]["gap_domain"],
        "gap_replay": result["benefit"]["gap_replay"],
        "ppl": result["ppl"],
        "seconds": result["seconds"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
