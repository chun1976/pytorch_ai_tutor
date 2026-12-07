#!/usr/bin/env python3
"""Kaggle kernel entry for the backfill suite (one session, many experiments)."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
ONLY = ""          # e.g. "prefs,rm,dpo" — substituted by push.sh when SUITE_ONLY is set
REPO = WORK / "repo"
OUT = WORK / "backfill_results"


def find_repo(timeout_s: int = 300) -> Path:
    deadline = time.time() + timeout_s
    while True:
        for pattern in ("/kaggle/input/*/step23", "/kaggle/input/*/*/step23"):
            for hit in sorted(glob.glob(pattern)):
                return Path(hit).parent
        for archive in sorted(glob.glob("/kaggle/input/*/*.zip")):
            target = WORK / "dataset"
            target.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(archive, target)
            for hit in sorted(glob.glob(str(target / "**/step23"), recursive=True)):
                return Path(hit).parent
        if time.time() > deadline:
            raise SystemExit("[fail] no 'step23/' under /kaggle/input")
        time.sleep(15)


def main() -> int:
    repo = find_repo()
    print(f"[kernel] repo: {repo}")
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(repo, REPO, symlinks=True)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, "experiments/backfill/suite.py",
           "--device", "cuda", "--out", str(OUT)]
    if ONLY:
        cmd += ["--only", ONLY]
    print(f"[kernel] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO), env=env)

    summary = OUT / "summary.json"
    if summary.exists():
        print("[kernel] summary:", summary.read_text(encoding="utf-8"))
    state = OUT / "suite_state.json"
    if state.exists():
        print("[kernel] state:", state.read_text(encoding="utf-8")[:4000])
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
