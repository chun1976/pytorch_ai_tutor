#!/usr/bin/env python3
"""#22 Parameter-Isolated Domain Adaptation: frozen general base + domain LoRA.

Protocol frozen in docs/research/domain-adaptation-22-preregistration.md.
No base weights are updated; only LoRA adapters on attention W_q/W_k/W_v are trainable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import distill  # noqa: E402
from distill import BPETokenizer, GPT, GPTConfig, kd_loss, load_ids  # noqa: E402
from domain_distill import pooled_ce_delta, ppl_from_blocks  # noqa: E402
from e2_retest_v2 import eval_blocks, final_metrics, gate_metrics  # noqa: E402

ROOT = HERE.parent
DEFAULT_TARGETS = ("W_q", "W_k", "W_v")
STAGE_SEEDS = {"P1": [42], "P2": [42], "P3": [42, 43, 44]}
GATE_SEEDS = (42, 43, 44)
P2_DIAGNOSTIC_CONFIGS = (
    {"name": "r2a4", "rank": 2, "alpha": 4.0},
    {"name": "r8a16", "rank": 8, "alpha": 16.0},
)
DATA_SHA_KEYS = (
    "domain/train.txt", "domain/dev.txt", "domain/test.txt",
    "general/train.txt", "general/dev.txt", "general/test.txt",
    "tokenizer.json", "shared_train.txt",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_data_sha256(paths: dict[str, Path | None]) -> dict[str, str | None]:
    return {key: (file_sha256(paths[key]) if paths.get(key) is not None else None)
            for key in DATA_SHA_KEYS}


class LoRALinear(nn.Module):
    """Frozen base linear + trainable low-rank adapter with explicit ON/OFF."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0,
                 dropout: float = 0.1):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / rank
        self.lora_A = nn.Linear(base.in_features, rank, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype)
        self.dropout = nn.Dropout(dropout)
        self.adapter_enabled = True
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.adapter_enabled:
            return base_out
        return base_out + self.scale * self.lora_B(self.dropout(self.lora_A(x)))


def inject_lora(model: nn.Module, targets: tuple[str, ...] = DEFAULT_TARGETS,
                rank: int = 4, alpha: float = 8.0, dropout: float = 0.1) -> int:
    """Replace matching nn.Linear children with LoRALinear; return replaced count."""
    replacements = []
    for module in list(model.modules()):
        for attr in targets:
            child = getattr(module, attr, None)
            if isinstance(child, nn.Linear):
                replacements.append((module, attr, child))
    for module, attr, child in replacements:
        setattr(module, attr, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
    return len(replacements)


def set_adapter_enabled(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.adapter_enabled = bool(enabled)


def freeze_non_lora(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_("lora_" in name)


def trainable_parameters(model: nn.Module) -> list[torch.nn.Parameter]:
    return [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def base_state_sha256(model: nn.Module) -> str:
    """SHA256 over all non-LoRA parameters/buffers (normalising `.base.` names)."""
    h = hashlib.sha256()
    items = []
    for name, param in model.named_parameters():
        if "lora_" in name:
            continue
        items.append((name.replace(".base.", "."), param.detach().cpu()))
    for name, buf in model.named_buffers():
        if "lora_" in name:
            continue
        items.append(("buffer:" + name.replace(".base.", "."), buf.detach().cpu()))
    for name, tensor in sorted(items, key=lambda item: item[0]):
        h.update(name.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def max_logit_diff(model_a: nn.Module, model_b: nn.Module,
                   ids: torch.Tensor, device: torch.device) -> float:
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        x = ids.unsqueeze(0).to(device) if ids.dim() == 1 else ids.to(device)
        a = model_a(x)["logits"]
        b = model_b(x)["logits"]
        return float((a - b).abs().max().item())


def load_base_checkpoint(path: Path, device: torch.device) -> tuple[GPT, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**payload["config"]))
    model.load_state_dict(payload["model"])
    model.to(device)
    meta = {
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "bytes": Path(path).stat().st_size,
        "file": Path(path).name,
        "config": payload.get("config", {}),
    }
    return model, meta


def load_teacher_checkpoint(path: Path, device: torch.device) -> tuple[GPT, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    teacher = GPT(GPTConfig(**payload["config"]))
    teacher.load_state_dict(payload["model"])
    teacher.to(device).eval()
    meta = {
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "bytes": Path(path).stat().st_size,
        "file": Path(path).name,
        "params": sum(p.numel() for p in teacher.parameters()),
    }
    return teacher, meta


def train_lora_adapter(model, teacher, train_ids: torch.Tensor, *,
                       steps: int, batch_size: int, seq_len: int, lr: float,
                       alpha: float, temperature: float, seed: int,
                       device: torch.device,
                       domain_dev_ids: torch.Tensor,
                       general_dev_ids: torch.Tensor,
                       dev_every: int = 200,
                       eval_batch_size: int = 32) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    params = trainable_parameters(model)
    if not params:
        raise ValueError("no trainable LoRA parameters")
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    teacher.eval()
    model.train()
    set_adapter_enabled(model, True)
    curve: list[dict] = []
    only_lora_gradients = True
    checked_grads = False
    for step, chunk in enumerate(
        distill.batches(train_ids, steps, batch_size, seq_len, rng), start=1
    ):
        inputs = chunk.to(device)
        out = model(inputs, labels=inputs)
        with torch.no_grad():
            t_logits = teacher(inputs)["logits"]
        kl = kd_loss(out["logits"][:, :-1], t_logits[:, :-1], temperature)
        loss = alpha * out["loss"] + (1.0 - alpha) * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not checked_grads:
            for name, param in model.named_parameters():
                if "lora_" not in name and param.grad is not None:
                    if float(param.grad.detach().abs().max().item()) > 0.0:
                        only_lora_gradients = False
            checked_grads = True
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step % dev_every == 0 or step == steps:
            set_adapter_enabled(model, True)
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
    return curve, {"only_lora_gradients": only_lora_gradients,
                   "gradient_check_performed": checked_grads}


def evaluate_condition(model, ids: torch.Tensor, *, adapter_enabled: bool,
                       seq_len: int = 128, batch_size: int = 32,
                       device: torch.device | None = None) -> list[float]:
    set_adapter_enabled(model, adapter_enabled)
    return eval_blocks(model, ids, seq_len=seq_len, batch_size=batch_size,
                       device=device)


def _mean_ce(ce_by_seed: dict[int, list[float]]) -> float:
    values = [x for seed in sorted(ce_by_seed) for x in ce_by_seed[seed]]
    if not values:
        raise ValueError("empty CE blocks")
    return sum(values) / len(values)


def summarize_adapt22(blocks: dict[str, dict[str, dict[int, list[float]]]],
                      gate_passed: bool = True, rounds: int = 2000) -> dict:
    """Pure Benefit/Retention/Interference/verdict analysis for #22."""
    for arm in ("adapter_off", "adapter_on"):
        for split in ("domain_test", "general_test"):
            if arm not in blocks or split not in blocks[arm]:
                raise ValueError(f"missing blocks: {arm}/{split}")
    for arm, split in (("domain_base", "domain_test"), ("domain_kd", "domain_test"),
                       ("domain_kd", "general_test"), ("general_base", "general_test")):
        if arm not in blocks or split not in blocks[arm]:
            raise ValueError(f"missing baseline blocks: {arm}/{split}")

    off_d = blocks["adapter_off"]["domain_test"]
    off_g = blocks["adapter_off"]["general_test"]
    on_d = blocks["adapter_on"]["domain_test"]
    on_g = blocks["adapter_on"]["general_test"]
    base_d = blocks["domain_base"]["domain_test"]
    kd_d = blocks["domain_kd"]["domain_test"]
    kd_g = blocks["domain_kd"]["general_test"]
    gen_g = blocks["general_base"]["general_test"]

    mean = lambda ce: _mean_ce(ce)
    gap_domain = mean(kd_g) - mean(gen_g)
    gap_adapter = mean(on_g) - mean(off_g)
    benefit_value = (1.0 - gap_adapter / gap_domain) if gap_domain > 0 else None

    benefit_delta = final_metrics(kd_g, on_g, rounds=rounds)
    b_ci = benefit_delta["mean_seed_delta_ce_minus_base"]["ci95"]
    benefit_passed = bool(
        gap_domain > 0 and gap_adapter <= 0.5 * gap_domain
        and b_ci[1] < 0 and benefit_delta["all_seeds_better"]
    )
    benefit_refuted = bool(b_ci[0] > 0)

    delta_h1_control = mean(kd_d) - mean(base_d)
    delta_adapter_vs_base = mean(on_d) - mean(base_d)
    retention_ratio = (delta_adapter_vs_base / delta_h1_control
                       if delta_h1_control < 0 else None)
    retention_delta = final_metrics(base_d, on_d, rounds=rounds)
    r_ci = retention_delta["mean_seed_delta_ce_minus_base"]["ci95"]
    retention_passed = bool(
        delta_h1_control < 0
        and delta_adapter_vs_base <= 0.8 * delta_h1_control
        and r_ci[1] < 0 and retention_delta["all_seeds_better"]
    )

    interference_general = pooled_ce_delta(off_g, on_g, rounds=rounds)
    gap_adapter_stats = pooled_ce_delta(off_g, on_g, rounds=rounds)
    domain_effect = pooled_ce_delta(off_d, on_d, rounds=rounds)
    int_ci = interference_general["ci95"]
    if int_ci[0] > 0:
        interference_class = "positive_interference"
    elif int_ci[1] < 0:
        interference_class = "negative_interference"
    else:
        interference_class = "no_detectable_interference"

    if not gate_passed:
        verdict = "manipulation_failed"
    elif benefit_passed and retention_passed:
        verdict = "confirmed"
    elif benefit_passed:
        verdict = "partial"
    elif benefit_refuted:
        verdict = "refuted"
    else:
        verdict = "not_confirmed"

    ppl = {
        "domain_test": {
            "adapter_off": ppl_from_blocks(off_d),
            "adapter_on": ppl_from_blocks(on_d),
            "domain_base": ppl_from_blocks(base_d),
            "domain_kd": ppl_from_blocks(kd_d),
            "general_base": ppl_from_blocks(blocks["general_base"]["domain_test"])
            if "domain_test" in blocks["general_base"] else None,
        },
        "general_test": {
            "adapter_off": ppl_from_blocks(off_g),
            "adapter_on": ppl_from_blocks(on_g),
            "general_base": ppl_from_blocks(gen_g),
            "domain_kd": ppl_from_blocks(kd_g),
            "domain_base": ppl_from_blocks(blocks["domain_base"]["general_test"])
            if "general_test" in blocks["domain_base"] else None,
        },
    }
    ppl["domain_test"]["base_off"] = ppl["domain_test"]["adapter_off"]
    ppl["general_test"]["base_off"] = ppl["general_test"]["adapter_off"]
    return {
        "verdict": verdict,
        "benefit": {
            "metric": "general_test: adapter_on - domain_kd",
            "passed": benefit_passed,
            "delta": benefit_delta["mean_seed_delta_ce_minus_base"],
            "per_seed": benefit_delta["per_seed"],
            "all_seeds_better": benefit_delta["all_seeds_better"],
            "gap_domain": round(gap_domain, 6),
            "gap_adapter": round(gap_adapter, 6),
            "gap_adapter_ci95": gap_adapter_stats["ci95"],
            "gap_adapter_per_seed": gap_adapter_stats["per_seed"],
            "gap_reduction": round(benefit_value, 6) if benefit_value is not None else None,
            "benefit": round(benefit_value, 6) if benefit_value is not None else None,
        },
        "retention": {
            "metric": "domain_test: adapter_on - domain_base",
            "passed": retention_passed,
            "delta": retention_delta["mean_seed_delta_ce_minus_base"],
            "per_seed": retention_delta["per_seed"],
            "all_seeds_better": retention_delta["all_seeds_better"],
            "delta_adapter_vs_base": round(delta_adapter_vs_base, 6),
            "delta_replay_vs_base": round(delta_adapter_vs_base, 6),
            "delta_h1_control": round(delta_h1_control, 6),
            "retention_ratio": round(retention_ratio, 6) if retention_ratio is not None else None,
        },
        "interference": {
            "general": {
                "delta": interference_general["mean"],
                "ci95": interference_general["ci95"],
                "per_seed": interference_general["per_seed"],
                "classification": interference_class,
            },
            "domain_effect": {
                "delta": domain_effect["mean"],
                "ci95": domain_effect["ci95"],
                "per_seed": domain_effect["per_seed"],
            },
        },
        "ppl": ppl,
        "arm_mean_ce": {
            "domain_test": {"adapter_off": round(mean(off_d), 6),
                            "adapter_on": round(mean(on_d), 6),
                            "domain_base": round(mean(base_d), 6),
                            "domain_kd": round(mean(kd_d), 6)},
            "general_test": {"adapter_off": round(mean(off_g), 6),
                             "adapter_on": round(mean(on_g), 6),
                             "domain_kd": round(mean(kd_g), 6),
                             "general_base": round(mean(gen_g), 6)},
        },
    }


def _load_baseline_blocks(path: Path, seeds: list[int]) -> dict:
    z = np.load(path, allow_pickle=False)
    def arr(key: str) -> dict[int, list[float]]:
        return {seed: [float(x) for x in z[key.format(seed=seed)]] for seed in seeds}
    return {
        "domain_base": {"domain_test": arr("test/domain_base/seed{seed}/domain_test"),
                        "general_test": arr("test/domain_base/seed{seed}/general_test")},
        "domain_kd": {"domain_test": arr("test/domain_kd/seed{seed}/domain_test"),
                      "general_test": arr("test/domain_kd/seed{seed}/general_test")},
        "general_base": {"domain_test": arr("test/general_base/seed{seed}/domain_test"),
                         "general_test": arr("test/general_base/seed{seed}/general_test")},
    }


def _load_baseline_gate(path: Path) -> dict:
    """Recompute the archived #21b effective-teacher gate on all three gate seeds."""
    z = np.load(path, allow_pickle=False)
    teacher = [float(x) for x in z["gate/teacher/domain_dev"]]
    base = {seed: [float(x) for x in z[f"gate/domain_base/seed{seed}/domain_dev"]]
            for seed in GATE_SEEDS}
    return gate_metrics(teacher, base)


def manipulation_passed(result: dict) -> bool:
    """Check frozen-base / LoRA-isolation manipulation gates recorded in a result."""
    man = result.get("manipulation") or {}
    return bool(
        man.get("base_weight_drift") == 0
        and man.get("base_sha_before_after_equal") is True
        and man.get("only_lora_gradients") is True
        and man.get("adapter_off_equals_base") is True
        and float(man.get("adapter_off_max_logit_diff", 1.0)) <= 1e-7
        and float(man.get("adapter_off_vs_baseline_max_abs_diff", 1.0)) <= 1e-4
        and not man.get("errors")
    )


def stage_passed(result: dict, stage: str) -> bool:
    """Stage gate for the frozen P1/P2/P3 matrix.

    P1/P2 are single-seed diagnostics and must not emit a final verdict.
    P3 must be the 3-seed final run with final_verdict_applicable=True.
    """
    if result.get("stage") != stage:
        return False
    if result.get("verdict") in ("integrity_failed", "manipulation_failed"):
        return False
    if not manipulation_passed(result):
        return False
    if stage in ("P1", "P2"):
        return bool(
            result.get("verdict") == "diagnostic_only"
            and result.get("diagnostic_only") is True
            and result.get("final_verdict_applicable") is False
        )
    if stage == "P3":
        return bool(
            result.get("diagnostic_only") is False
            and result.get("final_verdict_applicable") is True
            and result.get("verdict") in
            ("confirmed", "partial", "refuted", "not_confirmed")
        )
    return False


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def _save_adapter_checkpoint(model, path: Path, base_meta: dict, lora_cfg: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: param.detach().cpu() for name, param in model.named_parameters()
             if "lora_" in name}
    payload = {"lora_config": lora_cfg, "adapter_state_dict": state,
               "base_checkpoint_sha256": base_meta["sha256"],
               "base_checkpoint_file": base_meta["file"]}
    torch.save(payload, path)
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="#22 parameter-isolated domain adaptation")
    parser.add_argument("--base-dir", required=True,
                        help="dir containing seed{seed}.pt general_base checkpoints")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--domain-train", required=True)
    parser.add_argument("--domain-dev", required=True)
    parser.add_argument("--domain-test", required=True)
    parser.add_argument("--general-dev", required=True)
    parser.add_argument("--general-test", required=True)
    parser.add_argument("--general-train", default=None,
                        help="optional: included in data_sha256 (all 8 contract files)")
    parser.add_argument("--shared-train", default=None,
                        help="optional: included in data_sha256 (all 8 contract files)")
    parser.add_argument("--baseline-blocks", required=True,
                        help="#21b domain_replay_blocks.npz (read-only baseline)")
    parser.add_argument("--stage", choices=("P1", "P2", "P3"), default="P3",
                        help="frozen experiment matrix stage (P1/P2 diagnostic, P3 final)")
    parser.add_argument("--diagnostic-label", default=None,
                        help="label for P2 capacity diagnostic (e.g. r2a4)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    parser.add_argument("--dev-every", type=int, default=200)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", required=True)
    parser.add_argument("--blocks-out", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    args = parser.parse_args()

    expected_seeds = STAGE_SEEDS[args.stage]
    if list(args.seeds) != expected_seeds:
        raise SystemExit(
            f"[stage {args.stage}] requires seeds {expected_seeds}, got {args.seeds}")
    diagnostic_only = args.stage in ("P1", "P2")
    if args.stage == "P2" and not args.diagnostic_label:
        args.diagnostic_label = f"r{args.lora_rank}a{args.lora_alpha:g}"

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device, device_name = torch.device("cuda"), "cuda"
    else:
        device, device_name = torch.device("cpu"), "cpu"

    out_path = Path(args.out)
    blocks_out = Path(args.blocks_out) if args.blocks_out else \
        out_path.with_name("domain_adapt22_blocks.npz")
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else \
        out_path.parent / "domain_adapt22_checkpoints"
    lora_cfg = {
        "rank": args.lora_rank, "alpha": args.lora_alpha,
        "dropout": args.lora_dropout, "target_modules": list(args.targets),
        "scale": args.lora_alpha / args.lora_rank,
        "init_rng": "torch.manual_seed(seed) before inject_lora",
        "A_init": "kaiming_uniform_(a=sqrt(5))",
        "B_init": "zeros",
    }
    data_sha256 = compute_data_sha256({
        "domain/train.txt": Path(args.domain_train),
        "domain/dev.txt": Path(args.domain_dev),
        "domain/test.txt": Path(args.domain_test),
        "general/train.txt": Path(args.general_train) if args.general_train else None,
        "general/dev.txt": Path(args.general_dev),
        "general/test.txt": Path(args.general_test),
        "tokenizer.json": Path(args.tokenizer),
        "shared_train.txt": Path(args.shared_train) if args.shared_train else None,
    })
    base_fields = {
        "experiment": "#22-parameter-isolated-domain-adaptation",
        "stage": args.stage,
        "diagnostic_only": diagnostic_only,
        "final_verdict_applicable": not diagnostic_only,
        "diagnostic_label": args.diagnostic_label,
        "seeds": args.seeds,
        "lora": lora_cfg,
        "data_sha256": data_sha256,
    }
    started = time.perf_counter()
    tokenizer = BPETokenizer.load(args.tokenizer)
    vocab = len(tokenizer)
    d_train = load_ids(tokenizer, Path(args.domain_train))
    d_dev = load_ids(tokenizer, Path(args.domain_dev))
    g_dev = load_ids(tokenizer, Path(args.general_dev))

    baseline_gate = _load_baseline_gate(Path(args.baseline_blocks))
    if not baseline_gate.get("passed", False):
        _save_json(out_path, {
            **base_fields,
            "verdict": "manipulation_failed",
            "reason": "archived #21b teacher gate did not pass",
            "gate_reference": baseline_gate,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        return
    baseline = _load_baseline_blocks(Path(args.baseline_blocks), args.seeds)

    teacher, teacher_meta = load_teacher_checkpoint(Path(args.teacher), device)
    base_checkpoints = {}
    adapter_checkpoints = {}
    dev_curves = {}
    blocks: dict[str, dict[str, dict[int, list[float]]]] = {
        "adapter_off": {"domain_test": {}, "general_test": {}},
        "adapter_on": {"domain_test": {}, "general_test": {}},
        **{arm: {"domain_test": dict(vals["domain_test"]),
                 "general_test": dict(vals["general_test"])}
           for arm, vals in baseline.items()},
    }
    manipulation_ok = True
    manipulation_errors = []
    max_off_diff_logits = 0.0
    base_drift_total = 0
    trainable_count = total_count = None
    only_lora_grads_all = True
    off_vs_baseline_max = 0.0

    for seed in args.seeds:
        base_path = Path(args.base_dir) / f"seed{seed}.pt"
        if not base_path.exists():
            _save_json(out_path, {
                **base_fields,
                "verdict": "integrity_failed",
                "reason": f"missing base checkpoint: {base_path}",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            return
        base_model, base_meta = load_base_checkpoint(base_path, device)
        base_checkpoints[str(seed)] = base_meta
        hash_before = base_state_sha256(base_model)
        # fixed sample logits from untouched base for OFF-equivalence check
        sample_ids = d_dev[:args.seq_len + 1]
        with torch.no_grad():
            base_model.eval()
            base_logits_sample = base_model(sample_ids.unsqueeze(0).to(device))["logits"]

        torch.manual_seed(seed)
        n_replaced = inject_lora(base_model, tuple(args.targets), rank=args.lora_rank,
                                 alpha=args.lora_alpha, dropout=args.lora_dropout)
        freeze_non_lora(base_model)
        trainable_count, total_count = count_parameters(base_model)
        set_adapter_enabled(base_model, False)
        with torch.no_grad():
            base_model.eval()
            off_logits_sample = base_model(sample_ids.unsqueeze(0).to(device))["logits"]
        diff_logits = float((off_logits_sample - base_logits_sample).abs().max().item())
        max_off_diff_logits = max(max_off_diff_logits, diff_logits)
        hash_injected = base_state_sha256(base_model)
        if hash_injected != hash_before:
            manipulation_ok = False
            manipulation_errors.append(f"seed{seed}: base hash changed at injection")
        if n_replaced == 0:
            manipulation_ok = False
            manipulation_errors.append(f"seed{seed}: no LoRA modules replaced")

        set_adapter_enabled(base_model, True)
        curve, grad_info = train_lora_adapter(
            base_model, teacher, d_train, steps=args.steps,
            batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
            alpha=args.alpha, temperature=args.temperature, seed=seed,
            device=device, domain_dev_ids=d_dev, general_dev_ids=g_dev,
            dev_every=args.dev_every, eval_batch_size=args.eval_batch_size,
        )
        dev_curves[str(seed)] = curve
        only_lora_grads_all &= bool(grad_info["only_lora_gradients"])
        hash_after = base_state_sha256(base_model)
        if hash_after != hash_before:
            base_drift_total += 1
            manipulation_ok = False
            manipulation_errors.append(f"seed{seed}: base weights changed during training")
        # adapter OFF equivalence after training (sample)
        set_adapter_enabled(base_model, False)
        with torch.no_grad():
            base_model.eval()
            off_logits_after = base_model(sample_ids.unsqueeze(0).to(device))["logits"]
        diff_after = float((off_logits_after - base_logits_sample).abs().max().item())
        max_off_diff_logits = max(max_off_diff_logits, diff_after)
        if diff_after > 1e-7:
            manipulation_ok = False
            manipulation_errors.append(f"seed{seed}: OFF logits differ from base")
        # adapter checkpoint
        ckpt = _save_adapter_checkpoint(
            base_model, ckpt_dir / f"seed{seed}.pt", base_meta, lora_cfg)
        adapter_checkpoints[str(seed)] = ckpt

        # Test evaluation only after training/integrity checks for this seed.
        d_test = load_ids(tokenizer, Path(args.domain_test))
        g_test = load_ids(tokenizer, Path(args.general_test))
        off_d = evaluate_condition(base_model, d_test, adapter_enabled=False,
                                   seq_len=args.seq_len,
                                   batch_size=args.eval_batch_size, device=device)
        on_d = evaluate_condition(base_model, d_test, adapter_enabled=True,
                                  seq_len=args.seq_len,
                                  batch_size=args.eval_batch_size, device=device)
        off_g = evaluate_condition(base_model, g_test, adapter_enabled=False,
                                   seq_len=args.seq_len,
                                   batch_size=args.eval_batch_size, device=device)
        on_g = evaluate_condition(base_model, g_test, adapter_enabled=True,
                                  seq_len=args.seq_len,
                                  batch_size=args.eval_batch_size, device=device)
        blocks["adapter_off"]["domain_test"][seed] = off_d
        blocks["adapter_on"]["domain_test"][seed] = on_d
        blocks["adapter_off"]["general_test"][seed] = off_g
        blocks["adapter_on"]["general_test"][seed] = on_g
        # integrity: OFF must match archived #21b general_base blocks
        for off_arr, ref_arr in (
            (off_d, baseline["general_base"]["domain_test"][seed]),
            (off_g, baseline["general_base"]["general_test"][seed]),
        ):
            if len(off_arr) != len(ref_arr):
                manipulation_ok = False
                manipulation_errors.append(f"seed{seed}: OFF block count mismatch")
            else:
                off_vs_baseline_max = max(
                    off_vs_baseline_max,
                    max((abs(a - b) for a, b in zip(off_arr, ref_arr)), default=0.0),
                )
        print(f"[seed={seed}] base_sha={base_meta['sha256'][:10]} "
              f"trainable={trainable_count}/{total_count} "
              f"off_diff={diff_after:.2e} dev_end={curve[-1]['domain_dev']['ce']:.4f}",
              flush=True)

    if not manipulation_ok:
        verdict = "manipulation_failed"
        summary = None
    elif off_vs_baseline_max > 1e-4:
        verdict = "integrity_failed"
        summary = None
        manipulation_errors.append(
            f"adapter OFF differs from archived general_base blocks: {off_vs_baseline_max:.3e}")
    else:
        summary = summarize_adapt22(blocks, gate_passed=True)
        verdict = "diagnostic_only" if diagnostic_only else summary["verdict"]

    blocks_arrays = {}
    for arm in ("adapter_off", "adapter_on"):
        for split in ("domain_test", "general_test"):
            for seed, values in blocks[arm][split].items():
                blocks_arrays[f"test/{arm}/seed{seed}/{split}"] = values
    blocks_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(blocks_out, **{k: np.asarray(v, dtype=np.float64)
                                       for k, v in blocks_arrays.items()})
    blocks_info = {
        "file": blocks_out.name,
        "sha256": hashlib.sha256(blocks_out.read_bytes()).hexdigest(),
        "bytes": blocks_out.stat().st_size,
        "arrays": len(blocks_arrays),
    }

    result = {
        **base_fields,
        "verdict": verdict,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "base_checkpoints": base_checkpoints,
        "teacher_checkpoint": teacher_meta,
        "gate_reference": baseline_gate,
        "manipulation": {
            "base_weight_drift": base_drift_total,
            "base_sha_before_after_equal": base_drift_total == 0,
            "trainable_params": trainable_count,
            "total_params": total_count,
            "trainable_ratio": round(trainable_count / total_count, 6)
            if trainable_count and total_count else None,
            "only_lora_gradients": bool(only_lora_grads_all),
            "adapter_off_max_logit_diff": max_off_diff_logits,
            "adapter_off_equals_base": bool(max_off_diff_logits <= 1e-7),
            "adapter_off_vs_baseline_max_abs_diff": off_vs_baseline_max,
            "errors": manipulation_errors,
        },
        "benefit": summary["benefit"] if summary else None,
        "retention": summary["retention"] if summary else None,
        "interference": summary["interference"] if summary else None,
        "ppl": summary["ppl"] if summary else None,
        "arm_mean_ce": summary["arm_mean_ce"] if summary else None,
        "diagnostic_summary_verdict": (summary["verdict"]
                                       if diagnostic_only and summary else None),
        "blocks": {
            "domain_test": len(blocks["adapter_off"]["domain_test"][args.seeds[0]]),
            "general_test": len(blocks["adapter_off"]["general_test"][args.seeds[0]]),
        },
        "blocks_file": blocks_info,
        "checkpoints": adapter_checkpoints,
        "dev_curves": dev_curves,
        "seconds": round(time.perf_counter() - started, 1),
        "device": device_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_json(out_path, result)
    print(json.dumps({
        "verdict": verdict,
        "manipulation": result["manipulation"],
        "benefit": result["benefit"]["delta"] if summary else None,
        "retention": result["retention"]["delta"] if summary else None,
        "interference": result["interference"]["general"] if summary else None,
        "seconds": result["seconds"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
