#!/usr/bin/env python3
"""Verify #21b summary JSON against raw per-block CE arrays and provenance SHA256."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from domain_replay import summarize_replay  # noqa: E402
from e2_retest_v2 import gate_metrics  # noqa: E402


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


def verify_package(result_path: Path, blocks_path: Path,
                   provenance_path: Path | None = None,
                   check_fingerprints: bool = False) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    raw = np.load(blocks_path, allow_pickle=False)
    arrays = {key: [float(x) for x in raw[key]] for key in raw.files}
    checks: dict[str, bool] = {}
    errors: list[str] = []

    def mark(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = bool(ok)
        if not ok:
            errors.append(f"{name}: {detail or 'mismatch'}")

    arms = ("domain_base", "domain_kd", "replay_kd", "general_base")
    splits = ("domain_test", "general_test")
    test_blocks: dict[str, dict[str, dict[int, list[float]]]] = {}
    for arm in arms:
        test_blocks[arm] = {}
        for split in splits:
            test_blocks[arm][split] = {}
            for seed in result["seeds"]:
                key = f"test/{arm}/seed{seed}/{split}"
                if key not in arrays:
                    mark(f"present:{key}", False, "missing array")
                    continue
                test_blocks[arm][split][seed] = arrays[key]
    if errors:
        return {"ok": False, "checks": checks, "errors": errors}

    # Gate recomputation.
    gate_base = {
        seed: arrays[f"gate/domain_base/seed{seed}/domain_dev"]
        for seed in result["seeds"]
    }
    gate_re = gate_metrics(arrays["gate/teacher/domain_dev"], gate_base)
    rgate = result["gate"]
    mark("gate.passed", gate_re["passed"] == rgate.get("passed"))
    mark("gate.mean", _close(gate_re["teacher_minus_baseline_mean"]["mean"],
                             rgate["teacher_minus_baseline_mean"]["mean"]))
    for i in (0, 1):
        mark(f"gate.ci[{i}]", _close(gate_re["teacher_minus_baseline_mean"]["ci95"][i],
                                     rgate["teacher_minus_baseline_mean"]["ci95"][i]))

    # Recompute benefit/retention/verdict from raw block arrays.
    summary = summarize_replay(test_blocks, rgate)
    mark("verdict", summary["verdict"] == result["verdict"],
         f"{summary['verdict']} != {result['verdict']}")
    for section in ("benefit", "retention"):
        rs = result[section]
        ss = summary[section]
        mark(f"{section}.passed", ss["passed"] == rs["passed"])
        mark(f"{section}.delta.mean", _close(ss["delta"]["mean"], rs["delta"]["mean"]))
        for i in (0, 1):
            mark(f"{section}.delta.ci[{i}]",
                 _close(ss["delta"]["ci95"][i], rs["delta"]["ci95"][i]))
    for key in ("gap_domain", "gap_replay", "gap_reduction"):
        mark(f"benefit.{key}", _close(summary["benefit"][key], result["benefit"][key]))
    for key in ("delta_replay_vs_base", "delta_h1_control"):
        mark(f"retention.{key}", _close(summary["retention"][key], result["retention"][key]))

    # PPL recomputation.
    def ppl(values: list[float]) -> float:
        return round(math.exp(sum(values) / len(values)), 3)

    mark("ppl.domain_test.teacher",
         _close(ppl(arrays["test/teacher/domain_test"]),
                result["ppl"]["domain_test"]["teacher"], tol=1e-3))
    mark("ppl.general_test.teacher",
         _close(ppl(arrays["test/teacher/general_test"]),
                result["ppl"]["general_test"]["teacher"], tol=1e-3))
    for split in splits:
        for arm in arms:
            vals = [x for seed in result["seeds"]
                    for x in test_blocks[arm][split][seed]]
            mark(f"ppl.{split}.{arm}",
                 _close(ppl(vals), result["ppl"][split][arm], tol=1e-3))

    # Provenance artifact hash and data match.
    if provenance_path is not None and Path(provenance_path).exists():
        prov = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
        expected_sha = prov.get("artifacts", {}).get("blocks_npz", {}).get("sha256")
        mark("provenance.blocks_sha256",
             expected_sha == _sha256(Path(blocks_path)),
             f"expected {expected_sha}, got {_sha256(Path(blocks_path))}")
        mark("provenance.data_match",
             prov.get("data_match", {}).get("all_match") is True)
        if check_fingerprints:
            for name, digest in prov.get("fingerprints", {}).items():
                path = HERE.parent / name
                mark(f"fingerprint:{name}",
                     path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()[:10] == digest)
    return {"ok": all(checks.values()), "checks": checks, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify #21b replay result against raw blocks")
    parser.add_argument("--result", default=str(HERE / "results" / "domain_replay.json"))
    parser.add_argument("--blocks", default=str(HERE / "results" / "domain_replay_blocks.npz"))
    parser.add_argument("--provenance", default=str(HERE / "results" / "domain_replay_provenance.json"))
    parser.add_argument("--check-fingerprints", action="store_true")
    args = parser.parse_args()
    out = verify_package(Path(args.result), Path(args.blocks),
                         Path(args.provenance), args.check_fingerprints)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
