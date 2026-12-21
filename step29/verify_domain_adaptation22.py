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

from domain_adapt22 import summarize_adapt22  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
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


def verify_package(result_path: Path, blocks_path: Path, baseline_path: Path,
                   provenance_path: Path | None = None,
                   check_fingerprints: bool = False) -> dict:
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

    blocks = _load_blocks(result, Path(blocks_path), Path(baseline_path))
    summary = summarize_adapt22(blocks, gate_passed=True)
    mark("verdict", summary["verdict"] == result["verdict"],
         f"{summary['verdict']} != {result['verdict']}")
    for section in ("benefit", "retention"):
        rs, ss = result[section], summary[section]
        mark(f"{section}.passed", ss["passed"] == rs["passed"])
        mark(f"{section}.delta.mean", _close(ss["delta"]["mean"], rs["delta"]["mean"]))
        for i in (0, 1):
            mark(f"{section}.delta.ci[{i}]",
                 _close(ss["delta"]["ci95"][i], rs["delta"]["ci95"][i]))
    for key in ("gap_domain", "gap_adapter", "benefit"):
        mark(f"benefit.{key}", _close(summary["benefit"][key], result["benefit"][key]))
    for key in ("delta_adapter_vs_base", "delta_h1_control", "retention_ratio"):
        mark(f"retention.{key}", _close(summary["retention"][key], result["retention"][key]))
    si, ri = summary["interference"]["general"], result["interference"]["general"]
    mark("interference.general.delta", _close(si["delta"], ri["delta"]))
    for i in (0, 1):
        mark(f"interference.general.ci[{i}]", _close(si["ci95"][i], ri["ci95"][i]))
    mark("interference.classification", si["classification"] == ri["classification"])

    for split in ("domain_test", "general_test"):
        for arm in ("adapter_off", "adapter_on"):
            mark(f"ppl.{split}.{arm}",
                 _close(summary["ppl"][split][arm], result["ppl"][split][arm], tol=1e-3))
    man = result.get("manipulation", {})
    mark("manipulation.base_weight_drift", man.get("base_weight_drift") == 0)
    mark("manipulation.base_sha_equal", man.get("base_sha_before_after_equal") is True)
    mark("manipulation.only_lora_gradients", man.get("only_lora_gradients") is True)
    mark("manipulation.off_logits", float(man.get("adapter_off_max_logit_diff", 1.0)) <= 1e-7)
    mark("manipulation.off_vs_baseline",
         float(man.get("adapter_off_vs_baseline_max_abs_diff", 1.0)) <= 1e-4)

    expected_blocks_sha = result.get("blocks_file", {}).get("sha256")
    actual_blocks_sha = _sha256(Path(blocks_path))
    mark("blocks_file.sha256", expected_blocks_sha == actual_blocks_sha,
         f"{expected_blocks_sha} != {actual_blocks_sha}")
    if provenance_path is not None and Path(provenance_path).exists():
        prov = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
        prov_sha = prov.get("artifacts", {}).get("blocks_npz", {}).get("sha256")
        mark("provenance.blocks_sha256", prov_sha == actual_blocks_sha)
        mark("provenance.data_match",
             prov.get("data_match", {}).get("all_match") is True)
        if check_fingerprints:
            for name, digest in prov.get("fingerprints", {}).items():
                path = HERE.parent / name
                mark(f"fingerprint:{name}",
                     path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()[:10] == digest)
    return {"ok": all(checks.values()), "checks": checks, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify #22 domain adaptation package")
    parser.add_argument("--result", default=str(HERE / "results" / "domain_adapt22.json"))
    parser.add_argument("--blocks", default=str(HERE / "results" / "domain_adapt22_blocks.npz"))
    parser.add_argument("--baseline-blocks", default=str(HERE / "results" / "domain_replay_blocks.npz"))
    parser.add_argument("--provenance", default=str(HERE / "results" / "domain_adapt22_provenance.json"))
    parser.add_argument("--check-fingerprints", action="store_true")
    args = parser.parse_args()
    out = verify_package(Path(args.result), Path(args.blocks), Path(args.baseline_blocks),
                         Path(args.provenance), args.check_fingerprints)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
