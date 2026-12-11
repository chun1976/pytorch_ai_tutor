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
        # Kaggle has used several mount layouts; search recursively instead of
        # hard-coding depths (observed: /kaggle/input/datasets/<owner>/<slug>/...).
        for hit in sorted(glob.glob("/kaggle/input/**/step29", recursive=True)):
            return Path(hit).parent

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
    report = out / "report.md"
    if report.exists():
        print(report.read_text(encoding="utf-8")[:4000])
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
