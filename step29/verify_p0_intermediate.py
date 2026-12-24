#!/usr/bin/env python3
"""Verify P0-followup result JSON against raw per-block CE arrays and baselines."""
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

from domain_replay_p0 import (  # noqa: E402
    CONFIGS,
    CONFIG_KEYS,
    DEFAULT_STEPS,
    EXPECTED_DATA_SHA,
    REPRO_TOL,
    _load_baseline_file,
    file_sha256,
    summarize_p0,
)


def _compare(expected, actual, path: str, checks: dict, errors: list,
             tol: float = 1e-6) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            checks[path] = False
            errors.append(f"{path}: expected dict, got {type(actual).__name__}")
            return
        for key, value in expected.items():
            if key not in actual:
                checks[f"{path}.{key}"] = False
                errors.append(f"{path}.{key}: missing")
                continue
            _compare(value, actual[key], f"{path}.{key}", checks, errors, tol)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            checks[path] = False
            errors.append(f"{path}: list length/type mismatch")
            return
        for i, (e, a) in enumerate(zip(expected, actual)):
            _compare(e, a, f"{path}[{i}]", checks, errors, tol)
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        ok = expected == actual
    else:
        try:
            ok = abs(float(expected) - float(actual)) <= tol
        except Exception:
            ok = False
    checks[path] = bool(ok)
    if not ok:
        errors.append(f"{path}: {expected!r} != {actual!r}")


def verify_package(result_path: Path, blocks_path: Path, baseline_dir: Path,
                   provenance_path: Path | None = None,
                   check_fingerprints: bool = False) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    raw = np.load(blocks_path, allow_pickle=False)
    seeds = [int(s) for s in result["seeds"]]
    steps = sorted(int(s) for s in result["steps"])
    checks: dict[str, bool] = {}
    errors: list[str] = []

    def mark(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = bool(ok)
        if not ok:
            errors.append(f"{name}: {detail or 'mismatch'}")

    # Frozen data/teacher baseline declarations.
    for key, expected in EXPECTED_DATA_SHA.items():
        mark(f"frozen.data_sha256:{key}", result.get("data_sha256", {}).get(key) == expected)
    for cfg in CONFIG_KEYS:
        meta = result.get("teachers", {}).get(cfg, {})
        mark(f"frozen.teacher_sha256:{cfg}", meta.get("sha256") == CONFIGS[cfg]["teacher_sha"])
        bpath = Path(baseline_dir) / CONFIGS[cfg]["baseline_file"]
        actual_s = file_sha256(bpath) if bpath.exists() else None
        mark(f"frozen.baseline_exists:{cfg}", bpath.exists())
        mark(f"frozen.baseline_sha256:{cfg}", actual_s == CONFIGS[cfg]["baseline_sha"])
        mark(f"result.baseline_sha256:{cfg}",
             result.get("baseline_sha256", {}).get(cfg) == CONFIGS[cfg]["baseline_sha"])

    # Load raw arrays.
    p0_raw = {cfg: {seed: {} for seed in seeds} for cfg in CONFIG_KEYS}
    missing = False
    for cfg in CONFIG_KEYS:
        for seed in seeds:
            for step in steps:
                pair = {}
                for split in ("domain_test", "general_test"):
                    key = f"test/{cfg}/seed{seed}/step{step}/{split}"
                    if key not in raw.files:
                        mark(f"present:{key}", False, "missing array")
                        missing = True
                    else:
                        pair[split] = [float(x) for x in raw[key]]
                if len(pair) == 2:
                    p0_raw[cfg][seed][step] = pair
    if missing:
        return {"ok": False, "checks": checks, "errors": errors}

    baselines = {}
    archived_final = {}
    gates = {}
    for cfg in CONFIG_KEYS:
        bpath = Path(baseline_dir) / CONFIGS[cfg]["baseline_file"]
        b, a, g = _load_baseline_file(bpath, seeds)
        baselines[cfg] = b
        archived_final[cfg] = a
        gates[cfg] = g

    p0_for_summary = {
        cfg: {
            s: {
                "domain_test": {seed: p0_raw[cfg][seed][s]["domain_test"] for seed in seeds},
                "general_test": {seed: p0_raw[cfg][seed][s]["general_test"] for seed in seeds},
            }
            for s in steps
        }
        for cfg in CONFIG_KEYS
    }
    repro = {"threshold": REPRO_TOL, "details": {}}
    max_diff = 0.0
    max_mean_delta = 0.0
    for cfg in CONFIG_KEYS:
        repro["details"][cfg] = {}
        for seed in seeds:
            repro["details"][cfg][str(seed)] = {}
            for split in ("domain_test", "general_test"):
                new = p0_for_summary[cfg][1000][split][seed]
                old = archived_final[cfg][split][seed]
                mx = max((abs(a - b) for a, b in zip(new, old)), default=0.0)
                md = abs((sum(new) / len(new)) - (sum(old) / len(old))) if new else 0.0
                max_diff = max(max_diff, mx)
                max_mean_delta = max(max_mean_delta, md)
                repro["details"][cfg][str(seed)][split] = {
                    "max_abs_diff": mx, "abs_mean_ce_delta": md}
    repro["max_abs_diff"] = max_diff
    repro["max_mean_ce_delta"] = max_mean_delta
    repro["passed"] = bool(max_diff <= REPRO_TOL and max_mean_delta <= REPRO_TOL)

    summary = summarize_p0(p0_for_summary, baselines, archived_final, gates, repro,
                           steps=steps)
    for key in ("verdict", "hypotheses", "verdict_flags",
                "dominance_evidence", "dual_threshold_evidence",
                "one_axis_evidence", "configs"):
        _compare(summary[key], result.get(key), key, checks, errors)
    for key in ("passed", "threshold", "max_abs_diff", "max_mean_ce_delta"):
        _compare(summary["reproduction"][key], result.get("reproduction", {}).get(key),
                 f"reproduction.{key}", checks, errors)

    expected_blocks_sha = result.get("blocks_file", {}).get("sha256")
    actual_blocks_sha = file_sha256(Path(blocks_path))
    mark("blocks_file.sha256", expected_blocks_sha == actual_blocks_sha,
         f"{expected_blocks_sha} != {actual_blocks_sha}")
    mark("blocks_file.arrays", result.get("blocks_file", {}).get("arrays") == len(raw.files))
    if provenance_path is not None and Path(provenance_path).exists():
        prov = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
        prov_sha = prov.get("artifacts", {}).get("blocks_npz", {}).get("sha256")
        mark("provenance.blocks_sha256", prov_sha == actual_blocks_sha)
        mark("provenance.data_match", prov.get("data_match", {}).get("all_match") is True)
        if check_fingerprints:
            for name, digest in prov.get("fingerprints", {}).items():
                path = HERE.parent / name
                mark(f"fingerprint:{name}",
                     path.exists()
                     and hashlib.sha256(path.read_bytes()).hexdigest()[:10] == digest)
    return {"ok": all(checks.values()), "checks": checks, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify P0-followup package")
    parser.add_argument("--result", default=str(HERE / "results" / "p0_intermediate.json"))
    parser.add_argument("--blocks", default=str(HERE / "results" / "p0_intermediate_blocks.npz"))
    parser.add_argument("--baseline-dir", default=str(HERE / "results"))
    parser.add_argument("--provenance", default=str(HERE / "results" / "p0_intermediate_provenance.json"))
    parser.add_argument("--check-fingerprints", action="store_true")
    args = parser.parse_args()
    out = verify_package(Path(args.result), Path(args.blocks), Path(args.baseline_dir),
                         Path(args.provenance), args.check_fingerprints)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
