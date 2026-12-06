#!/usr/bin/env python3
"""Step 23: measured values over time, kept separate from the expected windows.

A window is a *prediction*; a measurement is a *sample*. Replacing one with the
other makes the next machine look broken, so they live apart:

    results/expectations  → step23/expectations.py   (code, per tier)
    results/history       → results/measured_history.jsonl (data, per run)

The report compares the current run against both.

    python history.py --append            # call after a run
    python history.py --show              # print the table
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = "measured_history.jsonl"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from expectations import tier as device_tier  # noqa: E402


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def entry(results_dir: Path) -> dict:
    manifest = _read(results_dir / "run_manifest.json")
    pretrain = _read(results_dir / "pretrain" / "pretrain.json")
    speeds = sorted(rec["tokens_per_sec"] for rec in pretrain.get("records", [])
                    if rec.get("tokens_per_sec"))
    quant = _read(results_dir / "quant.json")
    serve = _read(results_dir / "serve.json")

    duration = None
    if manifest.get("started") and manifest.get("finished"):
        from datetime import datetime
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        try:
            duration = (datetime.strptime(manifest["finished"], fmt) -
                        datetime.strptime(manifest["started"], fmt)).total_seconds()
        except ValueError:
            duration = None

    device = manifest.get("device")
    return {
        "ts": manifest.get("finished"),
        "platform": manifest.get("platform"),
        "device": device,
        "tier": device_tier(device),
        "config_sha": manifest.get("config_sha256"),
        "git_commit": manifest.get("git_commit"),
        "exit_code": manifest.get("exit_code"),
        "tokens_per_sec": speeds[len(speeds) // 2] if speeds else None,
        "duration_s": duration,
        "compression_ratio": quant.get("compression_ratio"),
        "latency_p95_ms": serve.get("latency_p95_ms"),
    }


def path(results_dir: Path) -> Path:
    return results_dir / HISTORY


def load(results_dir: Path) -> list[dict]:
    file = path(results_dir)
    if not file.exists():
        return []
    rows = []
    for line in file.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def append(results_dir: Path) -> dict:
    record = entry(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with path(results_dir).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def median(results_dir: Path, key: str, tier: str | None = None,
           exclude_ts: str | None = None) -> tuple[float | None, int]:
    """Median of one metric, optionally for a single device tier."""
    values = [row[key] for row in load(results_dir)
              if row.get(key) is not None
              and (tier is None or row.get("tier") == tier)
              and (exclude_ts is None or row.get("ts") != exclude_ts)]
    if not values:
        return None, 0
    values.sort()
    return values[len(values) // 2], len(values)


def main() -> int:
    parser = argparse.ArgumentParser(description="measured history for the capstone")
    parser.add_argument("--results", default=str(HERE / "results"))
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    results = Path(args.results)
    if args.append:
        record = append(results)
        print(f"[history] appended: {record['platform']} {record['device']} "
              f"{record['tokens_per_sec']} tok/s")
    if args.show or not args.append:
        rows = load(results)
        if not rows:
            print("(history empty)")
            return 0
        print("| ts | platform | device | tier | tok/s | duration s | exit |")
        print("|---|---|---|---|---|---|---|")
        for row in rows[-10:]:
            print(f"| {row.get('ts')} | {row.get('platform')} | {row.get('device')} | "
                  f"{row.get('tier')} | {row.get('tokens_per_sec')} | "
                  f"{row.get('duration_s')} | {row.get('exit_code')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
