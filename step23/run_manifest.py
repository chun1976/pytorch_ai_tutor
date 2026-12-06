#!/usr/bin/env python3
"""Step 23: record where a GPU run happened (device, versions, git state).

Written by ``run_and_record.sh`` right after the pipeline finishes, so a log that
is pasted back from a notebook is self-describing: the numbers can be traced to
a config hash and a commit.

    python run_manifest.py --detect-platform          # prints modelscope|aistudio|...
    python run_manifest.py --config configs/cloud.yaml --log results/logs/x.log \
        --started 2026-12-06T10:00:00Z --exit-code 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform as py_platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def detect_platform() -> str:
    """Best-effort notebook host detection (override with ``PLATFORM=``)."""
    forced = os.environ.get("PLATFORM", "").strip().lower()
    if forced and forced != "auto":
        return forced
    checks = (
        ("aistudio", Path("/home/aistudio")),
        ("colab", Path("/content")),
        ("kaggle", Path("/kaggle")),
        ("modelscope", Path("/mnt/workspace")),
    )
    for name, marker in checks:
        if marker.is_dir():
            return name
    return "local"


def _git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=15)
        return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _device() -> dict:
    info: dict = {"torch": None, "cuda": None, "device": "cpu", "capability": None,
                  "vram_gb": None}
    try:
        import torch
    except ImportError:
        return info
    info["torch"] = torch.__version__
    info["cuda"] = torch.version.cuda
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        info["device"] = torch.cuda.get_device_name(0)
        info["capability"] = f"{major}.{minor}"
        info["vram_gb"] = round(props.total_memory / 1024 ** 3, 1)
        info["bf16_supported"] = major >= 8
    return info


def build(config: str, log: str, started: str, exit_code: int) -> dict:
    config_path = Path(config)
    if not config_path.is_absolute():
        config_path = HERE / config_path
    digest = None
    if config_path.exists():
        digest = hashlib.sha256(config_path.read_bytes()).hexdigest()[:16]
    return {
        "platform": detect_platform(),
        "hostname": socket.gethostname(),
        "python": sys.version.split()[0],
        "system": py_platform.platform(),
        **_device(),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "config": str(config),
        "config_sha256": digest,
        "started": started,
        "finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_code": exit_code,
        "log": log,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="record a capstone GPU run")
    parser.add_argument("--detect-platform", action="store_true")
    parser.add_argument("--config", default="configs/cloud_smoke.yaml")
    parser.add_argument("--log", default="")
    parser.add_argument("--started", default="")
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results" / "run_manifest.json"))
    args = parser.parse_args()

    if args.detect_platform:
        print(detect_platform())
        return 0

    payload = build(args.config, args.log, args.started, args.exit_code)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[manifest] {out}")
    for key in ("platform", "device", "capability", "torch", "vram_gb",
                "config_sha256", "exit_code"):
        print(f"  {key}: {payload.get(key)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
