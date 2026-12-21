#!/usr/bin/env python3
"""Verify #22 result JSON against raw adapter blocks, baseline blocks and provenance SHA."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from domain_adapt22 import (  # noqa: E402
    DATA_SHA_KEYS,
    GATE_SEEDS,
    summarize_adapt22,
)

FROZEN_DATA_SHA = {
    "domain/train.txt": "98d1bdce460bd645f4b548156e3cf648cf095caa80c0d09edfdebf289b8eb16c",
    "domain/dev.txt": "fde7a5022187a083b2955765d3ad8d1b8f3677072aa72fd6ef173580cb23c070",
    "domain/test.txt": "2b6ddc44d632366e20bf867f99aea2be3735a1922c8d1b76786fd42b567489df",
    "general/train.txt": "25bc9abcb8c765e599efd0e82bc77d5296fc2d0ad2f7fdbe7a18adc99002b71f",
    "general/dev.txt": "96bdc533065bd5fc653f0beaf89d827599babbc47df2b08bd261ef8efd9e5f2a",
    "general/test.txt": "4e9abad4f4879eec5dcc87eb9c776672305a470e103fc903c5f6c60cc3af9320",
    "tokenizer.json": "9d58f0e00a308e61769a216ff572baae17f4c6fe45e058d539ba2e92e36193d5",
    "shared_train.txt": "81ef9f63cae8cf4b2509bbdf84b14cc22e9576adbcec38afb68dee3f5eb2d1ab",
}
FROZEN_BASE_SHA = {
    "42": "1f59b382abd7622929d6ad5edefdaec77d5c9000e83e87a1c463c07663241295",
    "43": "d262da52875ff1b0d6b275797df8c0179619c9a1f95845b000fb4a6f2432ce57",
    "44": "c7eda5ef87ed1632285d6c99f740de5e5a60ab7963779870f0fd56ef738d1665",
}
FROZEN_BASE_BYTES = 2173373
FROZEN_TEACHER_SHA = "d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98"
FROZEN_TEACHER_BYTES = 118774417
FROZEN_BASELINE_SHA = "a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855"
FROZEN_GATE_MEAN = -0.346687
FROZEN_GATE_CI = (-0.349784, -0.343527)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _close(a, b, tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def _load_blocks(result: dict, blocks_path: Path, baseline_path: Path) -> dict:
    z = np.load(blocks_path, allow_pickle=False)
    base = np.load(baseline_path, allow_pickle=False)
    seeds = result["seeds"]
    blocks = {
        "adapter_off": {"domain_test": {}, "general_test": {}},
        "adapter_on": {"domain_test": {}, "general_test": {}},
        "domain_base": {"domain_test": {}, "general_test": {}},
        "domain_kd": {"domain_test": {}, "general_test": {}},
        "general_base": {"domain_test": {}, "general_test": {}},
    }
    for arm in ("adapter_off", "adapter_on"):
        for split in ("domain_test", "general_test"):
            for seed in seeds:
                key = f"test/{arm}/seed{seed}/{split}"
                if key not in z.files:
                    raise KeyError(f"missing array: {key}")
                blocks[arm][split][seed] = [float(x) for x in z[key]]
    for arm in ("domain_base", "domain_kd", "general_base"):
        for split in ("domain_test", "general_test"):
            for seed in seeds:
                key = f"test/{arm}/seed{seed}/{split}"
                if key not in base.files:
                    raise KeyError(f"missing baseline array: {key}")
                blocks[arm][split][seed] = [float(x) for x in base[key]]
    return blocks


def _check_frozen_inputs(result: dict, baseline_path: Path,
                         checks: dict[str, bool], errors: list[str]) -> None:
    def mark(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = bool(ok)
        if not ok:
            errors.append(f"{name}: {detail or 'mismatch'}")

    actual_baseline_sha = _sha256(baseline_path)
    mark("frozen.baseline_blocks_sha256",
         actual_baseline_sha == FROZEN_BASELINE_SHA,
         f"{actual_baseline_sha} != {FROZEN_BASELINE_SHA}")
    data_sha = result.get("data_sha256") or {}
    for key in DATA_SHA_KEYS:
        mark(f"frozen.data_sha256:{key}",
             data_sha.get(key) == FROZEN_DATA_SHA[key],
             f"{data_sha.get(key)} != {FROZEN_DATA_SHA[key]}")
    base_meta = result.get("base_checkpoints") or {}
    for seed in ("42", "43", "44"):
        meta = base_meta.get(seed) or {}
        mark(f"frozen.base_sha256:seed{seed}",
             meta.get("sha256") == FROZEN_BASE_SHA[seed])
        mark(f"frozen.base_bytes:seed{seed}", meta.get("bytes") == FROZEN_BASE_BYTES)
    teacher = result.get("teacher_checkpoint") or {}
    mark("frozen.teacher_sha256", teacher.get("sha256") == FROZEN_TEACHER_SHA)
    mark("frozen.teacher_bytes", teacher.get("bytes") == FROZEN_TEACHER_BYTES)
    gate = result.get("gate_reference") or {}
    mark("frozen.gate_passed", gate.get("passed") is True)
    mark("frozen.gate_blocks", gate.get("blocks") == 3125)
    tmb = gate.get("teacher_minus_baseline_mean") or {}
    mark("frozen.gate_mean", _close(tmb.get("mean"), FROZEN_GATE_MEAN))
    ci = tmb.get("ci95") or [None, None]
    mark("frozen.gate_ci0", _close(ci[0], FROZEN_GATE_CI[0]))
    mark("frozen.gate_ci1", _close(ci[1], FROZEN_GATE_CI[1]))
    per_seed = gate.get("per_seed_teacher_minus_baseline") or {}
    mark("frozen.gate_seeds", set(per_seed) == {str(s) for s in GATE_SEEDS})


def verify_package(result_path: Path, blocks_path: Path, baseline_path: Path,
                   provenance_path: Path | None = None,
                   check_fingerprints: bool = False,
                   check_frozen_inputs: bool = True) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    errors: list[str] = []

    def mark(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = bool(ok)
        if not ok:
            errors.append(f"{name}: {detail or 'mismatch'}")

    if result.get("verdict") in ("integrity_failed", "manipulation_failed"):
        mark("result.verdict_requires_manual_review", False,
             f"verdict={result.get('verdict')}")
        return {"ok": False, "checks": checks, "errors": errors}

    diagnostic = result.get("diagnostic_only") is True
    mark("stage.diagnostic_flag_consistent",
         (diagnostic and result.get("final_verdict_applicable") is False
          and result.get("stage") in ("P1", "P2"))
         or (not diagnostic and result.get("final_verdict_applicable") is True
             and result.get("stage") == "P3"),
         f"stage={result.get('stage')} diagnostic={diagnostic} "
         f"final={result.get('final_verdict_applicable')}")
    blocks = _load_blocks(result, Path(blocks_path), Path(baseline_path))
    summary = summarize_adapt22(blocks, gate_passed=True)
    if diagnostic:
        mark("verdict.diagnostic_only", result.get("verdict") == "diagnostic_only",
             f"verdict={result.get('verdict')}")
        mark("verdict.not_final", result.get("final_verdict_applicable") is False)
    else:
        mark("verdict", summary["verdict"] == result["verdict"],
             f"{summary['verdict']} != {result['verdict']}")
    for section in ("benefit", "retention"):
        rs, ss = result[section], summary[section]
        mark(f"{section}.passed", ss["passed"] == rs["passed"])
        mark(f"{section}.delta.mean", _close(ss["delta"]["mean"], rs["delta"]["mean"]))
        for i in (0, 1):
            mark(f"{section}.delta.ci[{i}]",
                 _close(ss["delta"]["ci95"][i], rs["delta"]["ci95"][i]))
    for key in ("gap_domain", "gap_adapter", "benefit", "gap_reduction"):
        mark(f"benefit.{key}", _close(summary["benefit"][key], result["benefit"][key]))
    for i in (0, 1):
        mark(f"benefit.gap_adapter_ci[{i}]",
             _close(summary["benefit"]["gap_adapter_ci95"][i],
                    result["benefit"]["gap_adapter_ci95"][i]))
    for key in ("delta_adapter_vs_base", "delta_replay_vs_base",
                "delta_h1_control", "retention_ratio"):
        mark(f"retention.{key}", _close(summary["retention"][key], result["retention"][key]))
    si, ri = summary["interference"]["general"], result["interference"]["general"]
    mark("interference.general.delta", _close(si["delta"], ri["delta"]))
    for i in (0, 1):
        mark(f"interference.general.ci[{i}]", _close(si["ci95"][i], ri["ci95"][i]))
    mark("interference.classification", si["classification"] == ri["classification"])

    for split in ("domain_test", "general_test"):
        for arm in ("adapter_off", "adapter_on", "base_off"):
            mark(f"ppl.{split}.{arm}",
                 _close(summary["ppl"][split][arm], result["ppl"][split][arm], tol=1e-3))
    man = result.get("manipulation", {})
    mark("manipulation.base_weight_drift", man.get("base_weight_drift") == 0)
    mark("manipulation.base_sha_equal", man.get("base_sha_before_after_equal") is True)
    mark("manipulation.only_lora_gradients", man.get("only_lora_gradients") is True)
    mark("manipulation.off_equals_base", man.get("adapter_off_equals_base") is True)
    mark("manipulation.off_logits", float(man.get("adapter_off_max_logit_diff", 1.0)) <= 1e-7)
    mark("manipulation.off_vs_baseline",
         float(man.get("adapter_off_vs_baseline_max_abs_diff", 1.0)) <= 1e-4)
    mark("lora.init_rng", bool(result.get("lora", {}).get("init_rng")))

    expected_blocks_sha = result.get("blocks_file", {}).get("sha256")
    actual_blocks_sha = _sha256(Path(blocks_path))
    mark("blocks_file.sha256", expected_blocks_sha == actual_blocks_sha,
         f"{expected_blocks_sha} != {actual_blocks_sha}")
    if check_frozen_inputs:
        _check_frozen_inputs(result, Path(baseline_path), checks, errors)
    if provenance_path is not None:
        prov_path = Path(provenance_path)
        if not prov_path.exists():
            if check_frozen_inputs:
                mark("provenance.exists", False, str(prov_path))
        else:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov_sha = prov.get("artifacts", {}).get("blocks_npz", {}).get("sha256")
            mark("provenance.blocks_sha256", prov_sha == actual_blocks_sha)
            mark("provenance.data_match",
                 prov.get("data_match", {}).get("all_match") is True)
            if check_frozen_inputs:
                mark("provenance.data_sha256", prov.get("sha256") == result.get("data_sha256"))
                prov_base = prov.get("base_checkpoints") or {}
                mark("provenance.base_sha256",
                     all((prov_base.get(seed) or {}).get("sha256") == FROZEN_BASE_SHA[seed]
                         for seed in ("42", "43", "44")))
                prov_teacher = prov.get("teacher_checkpoint") or {}
                mark("provenance.teacher_sha256",
                     prov_teacher.get("sha256") == FROZEN_TEACHER_SHA)
            if check_fingerprints:
                for name, digest in prov.get("fingerprints", {}).items():
                    path = HERE.parent / name
                    mark(f"fingerprint:{name}",
                         path.exists()
                         and hashlib.sha256(path.read_bytes()).hexdigest()[:10] == digest)
    return {"ok": all(checks.values()), "checks": checks, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify #22 domain adaptation package")
    parser.add_argument("--result", default=str(HERE / "results" / "domain_adapt22.json"))
    parser.add_argument("--blocks", default=str(HERE / "results" / "domain_adapt22_blocks.npz"))
    parser.add_argument("--baseline-blocks", default=str(HERE / "results" / "domain_replay_blocks.npz"))
    parser.add_argument("--provenance", default=str(HERE / "results" / "domain_adapt22_provenance.json"))
    parser.add_argument("--check-fingerprints", action="store_true")
    parser.add_argument("--skip-frozen-inputs", action="store_true",
                        help="only for synthetic smoke packages, never for archived results")
    args = parser.parse_args()
    out = verify_package(
        Path(args.result), Path(args.blocks), Path(args.baseline_blocks),
        Path(args.provenance), args.check_fingerprints,
        check_frozen_inputs=not args.skip_frozen_inputs,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
