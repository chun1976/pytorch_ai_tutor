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


def _gpu_driver() -> str:
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                               "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=15)
        return proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else "?"
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return "?"


def _gpu_stats(csv_path: str) -> dict:
    """Summarise ``nvidia-smi -l`` samples (timestamp, util%, mem_used, mem_total, temp, power)."""
    path = Path(csv_path)
    if not csv_path or not path.exists():
        return {}
    util, mem, samples = [], [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            used = float(parts[2])
        except ValueError:
            continue
        samples += 1
        mem.append(used)
        try:
            util.append(float(parts[1]))
        except ValueError:
            pass
    if not samples:
        return {}
    return {"gpu_samples": samples,
            "gpu_peak_mem_mb": round(max(mem), 0),
            "gpu_peak_util": round(max(util), 0) if util else None,
            "gpu_avg_util": round(sum(util) / len(util), 1) if util else None}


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


def _checkpoint_fingerprints(max_mb: float = 200.0,
                             root: Path | None = None) -> dict:
    """sha256 + size (+ param count when cheap) for every checkpoint.

    The zip does not carry weights; this is what lets someone else confirm the
    numbers came from the same model.
    """
    root = root or (HERE / "checkpoints")
    if not root.is_dir():
        return {}
    fingerprints = {}
    for file in sorted(root.rglob("*.pt")):
        try:
            size_mb = round(file.stat().st_size / 1024 ** 2, 2)
            digest = hashlib.sha256()
            with file.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            item = {"sha256": digest.hexdigest()[:16], "mb": size_mb}
            if size_mb <= max_mb:
                try:
                    import torch
                    payload = torch.load(file, map_location="cpu", weights_only=False)
                    state = payload.get("model") or payload.get("model_state_dict") or {}
                    item["params"] = sum(t.numel() for t in state.values()
                                         if hasattr(t, "numel"))
                except Exception:                      # noqa: BLE001
                    pass
            fingerprints[str(file.relative_to(root))] = item
        except OSError:
            continue
    return fingerprints


def _pip_freeze() -> list[str]:
    """Exact dependency versions; explains same-code-different-number surprises."""
    try:
        proc = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                              capture_output=True, text=True, timeout=120)
        return [line for line in proc.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.TimeoutExpired):
        return []


def _config_summary(path: Path) -> dict:
    """Small copy of the knobs, so the manifest is readable without the file."""
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:                                  # noqa: BLE001
        return {}
    keep = ("pretrain", "sft", "quant", "eval", "serve", "extension")
    summary = {"seed": data.get("seed"), "device": data.get("device"),
               "bf16": data.get("bf16")}
    summary.update({key: data.get(key, {}) for key in keep})
    return summary


def build(config: str, log: str, started: str, exit_code: int,
          gpu_csv: str = "") -> dict:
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
        "driver": _gpu_driver(),
        "git_commit": _git("rev-parse", "--short", "HEAD") or os.environ.get("GIT_COMMIT", ""),
        "git_dirty": bool(_git("status", "--porcelain")),
        "config": str(config),
        "config_sha256": digest,
        "config_summary": _config_summary(config_path) if config_path.exists() else {},
        "checkpoints": _checkpoint_fingerprints(),
        "started": started,
        "finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_code": exit_code,
        "log": log,
        **_gpu_stats(gpu_csv),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="record a capstone GPU run")
    parser.add_argument("--detect-platform", action="store_true")
    parser.add_argument("--config", default="configs/cloud_smoke.yaml")
    parser.add_argument("--log", default="")
    parser.add_argument("--started", default="")
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--gpu-csv", default="")
    parser.add_argument("--out", default=str(HERE / "results" / "run_manifest.json"))
    args = parser.parse_args()

    if args.detect_platform:
        print(detect_platform())
        return 0

    payload = build(args.config, args.log, args.started, args.exit_code,
                    gpu_csv=args.gpu_csv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    packages = _pip_freeze()
    if packages:
        (out.parent / "environment.txt").write_text(
            f"# python {sys.version.split()[0]}\n" + "\n".join(packages) + "\n",
            encoding="utf-8")
        payload["environment_file"] = "environment.txt"
        payload["packages"] = len(packages)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[manifest] {out}")
    for key in ("platform", "device", "capability", "driver", "torch", "vram_gb",
                "config_sha256", "exit_code", "gpu_samples", "gpu_peak_mem_mb",
                "gpu_peak_util"):
        if key in payload:
            print(f"  {key}: {payload.get(key)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
