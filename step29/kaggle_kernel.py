#!/usr/bin/env python3
"""Step 29 on Kaggle: ensure tokenizer, then run the pipeline on GPU."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "repo"


def find_repo(timeout_s: int = 300) -> Path:
    deadline = time.time() + timeout_s
    while True:
        # Kaggle has used several mount layouts; search recursively. Pick the
        # NEWEST copy when several versions are mounted at once.
        hits = glob.glob("/kaggle/input/**/step29", recursive=True)
        if hits:
            newest = max(hits, key=lambda hit: os.path.getmtime(hit))
            return Path(newest).parent

        # datasets uploaded with --dir-mode zip may arrive as a single archive
        for archive in sorted(glob.glob("/kaggle/input/*/*.zip")):
            target = WORK / "dataset"
            target.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(archive, target)
            for hit in sorted(glob.glob(str(target / "**/step29"), recursive=True)):
                return Path(hit).parent

        if time.time() > deadline:
            print("[diag] /kaggle/input contents:")
            for entry in sorted(glob.glob("/kaggle/input/*")):
                print("  ", entry, os.listdir(entry)[:8] if os.path.isdir(entry) else "(file)")
            raise SystemExit("[fail] no step29/ under /kaggle/input")
        time.sleep(15)


def main() -> int:
    repo = find_repo()
    import hashlib
    for probe in ("step29/arms.py", "step26/memory_store.py"):
        target = Path(repo) / probe
        digest = hashlib.sha256(target.read_bytes()).hexdigest()[:10] if target.exists() else "missing"
        print(f"[fingerprint] {probe} {digest}")
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(repo, REPO, symlinks=True)
    step12 = REPO / "step12"
    if not (step12 / "data" / "tokenizer.json").exists():
        subprocess.run([sys.executable, "prepare_corpus.py", "--source", "local",
                        "--chars", "200000", "--out-dir", "data"], cwd=step12, check=True)
        subprocess.run([sys.executable, "tokenizer.py", "--corpus", "data/train.txt",
                        "--vocab-size", "1024", "--mode", "char",
                        "--out", "data/tokenizer.json"], cwd=step12, check=True)
    if not (step12 / "checkpoints" / "latest.pt").exists():
        subprocess.run([sys.executable, "train_pretrain.py", "--preset", "tiny",
                        "--max-steps", "100", "--batch-size", "8", "--seq-len", "256",
                        "--device", "cuda", "--checkpoint-dir", "checkpoints",
                        "--results-dir", "results/pretrain"], cwd=step12, check=True)

    out = WORK / "step29_results"
    proc = subprocess.run([sys.executable, "capstone2_pipeline.py", "--config", "configs/cloud.yaml",
                           "--out", str(out)], cwd=REPO / "step29")
    # keep the results inside the repo copy so they are captured even if the
    # top-level working directory is not archived
    target = REPO / "step29" / "results"
    if out.exists():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(out, target)
    report = target / "report.md"
    if report.exists():
        print(report.read_text(encoding="utf-8")[:4000])
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
