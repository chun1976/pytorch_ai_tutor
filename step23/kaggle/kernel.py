#!/usr/bin/env python3
"""Kaggle script kernel: run the Step 23 capstone and print the report.

Kaggle runs this file (`kernel_type: script`). The repository is mounted read-only
under `/kaggle/input/<dataset-slug>/`, so everything is copied to `/kaggle/working`
first, then `run_and_record.sh` produces logs + manifest + handoff zip.

Nothing here is Kaggle-specific except the paths; running it locally does the same.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DATASET_GLOBS = ("/kaggle/input/*/step23", "/kaggle/input/*/*/step23")
DEFAULT_CONFIG = "configs/cloud_smoke.yaml"   # rewritten by push.sh when CONFIG is set
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
OUT = WORK / "capstone_results"


def find_repo(timeout_s: int = 300) -> Path:
    """Wait for the dataset mount: Kaggle attaches it while a new version processes."""
    deadline = time.time() + timeout_s
    while True:
        try:
            return _find_repo_once()
        except SystemExit:
            if time.time() > deadline:
                raise
            time.sleep(15)


def _find_repo_once() -> Path:
    # mount layouts have varied (observed: /kaggle/input/datasets/<owner>/<slug>/);
    # search recursively and pick the newest copy when several are mounted
    hits = glob.glob("/kaggle/input/**/step23", recursive=True)
    if hits:
        return Path(max(hits, key=lambda hit: os.path.getmtime(hit))).parent

    # Datasets uploaded with --dir-mode zip may arrive as a single archive.
    for archive in sorted(glob.glob("/kaggle/input/*/*.zip")):
        target = WORK / "dataset"
        target.mkdir(parents=True, exist_ok=True)
        shutil.unpack_archive(archive, target)
        for hit in sorted(glob.glob(str(target / "**/step23"), recursive=True)):
            return Path(hit).parent

    raise SystemExit("[fail] no 'step23/' under /kaggle/input — is the dataset attached?")


def main() -> int:
    repo = find_repo()
    import hashlib
    for probe in ("step23/pipeline.py", "step23/expectations.py"):
        target = Path(repo) / probe
        digest = hashlib.sha256(target.read_bytes()).hexdigest()[:10] if target.exists() else "missing"
        print(f"[fingerprint] {probe} {digest}")
    print(f"[kernel] repo: {repo}")

    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(repo, REPO, symlinks=True)
    step23 = REPO / "step23"
    if not step23.is_dir():
        raise SystemExit(f"[fail] {step23} missing after copy")

    env = dict(os.environ)
    version_file = REPO / "VERSION"
    if version_file.exists():
        env["GIT_COMMIT"] = version_file.read_text().strip()
    env.setdefault("CONFIG", DEFAULT_CONFIG)
    env.setdefault("PLATFORM", "kaggle")
    env.setdefault("RUN_ID", os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "kaggle"))

    print(f"[kernel] config={env['CONFIG']} platform={env['PLATFORM']}")
    proc = subprocess.run(["bash", "run_and_record.sh"], cwd=step23, env=env)

    results = step23 / "results"
    if results.is_dir():
        if OUT.exists():
            shutil.rmtree(OUT)
        shutil.copytree(results, OUT)
        report = OUT / "report.md"
        if report.exists():
            print("\n===== report.md (head) =====")
            print(report.read_text(encoding="utf-8")[:6000])
        archived = REPO / "step23" / "results"
        if archived.exists():
            shutil.rmtree(archived)
        shutil.copytree(OUT, archived)
        print(f"\n[kernel] artifacts under {OUT}")

    if proc.returncode != 0:
        print(f"[kernel] pipeline exited {proc.returncode} — see logs above", file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
