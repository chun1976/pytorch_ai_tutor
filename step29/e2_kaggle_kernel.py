#!/usr/bin/env python3
"""E2 retest on Kaggle T4: train small teacher, then distill vs CE-only student."""
from __future__ import annotations

import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "e2_repo"


def find_repo(timeout_s: int = 300) -> Path:
    deadline = time.time() + timeout_s
    while True:
        hits = glob.glob("/kaggle/input/**/step29", recursive=True)
        if hits:
            return Path(max(hits, key=lambda hit: os.path.getmtime(hit))).parent
        for archive in sorted(glob.glob("/kaggle/input/*/*.zip")):
            target = WORK / "dataset"
            target.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(archive, target)
            for hit in sorted(glob.glob(str(target / "**/step29"), recursive=True)):
                return Path(hit).parent
        if time.time() > deadline:
            raise SystemExit("[fail] no step29/ under /kaggle/input")
        time.sleep(15)


def run(cmd: list[str], cwd: Path) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> int:
    repo = find_repo()
    for probe in ("step29/distill.py", "step12/train_pretrain.py"):
        target = Path(repo) / probe
        digest = hashlib.sha256(target.read_bytes()).hexdigest()[:10]
        print(f"[fingerprint] {probe} {digest}", flush=True)
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(repo, REPO, symlinks=True)

    step12 = REPO / "step12"
    step29 = REPO / "step29"
    if not (step12 / "data" / "tokenizer.json").exists():
        run([sys.executable, "prepare_corpus.py", "--source", "local",
             "--chars", "200000", "--out-dir", "data"], step12)
        run([sys.executable, "tokenizer.py", "--corpus", "data/train.txt",
             "--vocab-size", "1024", "--mode", "char", "--out", "data/tokenizer.json"], step12)
    # path length / sampling settings must match the pre-registered protocol
    if not (step12 / "data" / "train.txt").exists():
        raise SystemExit("[fail] step12/data/train.txt missing after prepare")

    out_dir = WORK / "e2_out"
    teacher_dir = out_dir / "teacher"
    teacher_results = out_dir / "teacher_results"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    teacher_results.mkdir(parents=True, exist_ok=True)

    run([sys.executable, "train_pretrain.py", "--preset", "small",
         "--max-steps", "1200", "--batch-size", "16", "--grad-accum", "1",
         "--seq-len", "256", "--device", "cuda", "--seed", "42",
         "--checkpoint-dir", str(teacher_dir),
         "--results-dir", str(teacher_results),
         "--val-every", "300", "--sample-every", "600"], step12)

    teacher_ckpt = teacher_dir / "best.pt"
    if not teacher_ckpt.exists():
        teacher_ckpt = teacher_dir / "latest.pt"
    result_path = step29 / "results" / "e2_retest.json"
    run([sys.executable, "distill.py",
         "--teacher", str(teacher_ckpt),
         "--tokenizer", str(step12 / "data" / "tokenizer.json"),
         "--train", str(step12 / "data" / "train.txt"),
         "--val", str(step12 / "data" / "val.txt"),
         "--steps", "1000", "--batch-size", "8", "--seq-len", "128",
         "--lr", "3e-4", "--alpha", "0.5", "--temperature", "2.0",
         "--val-chunks", "96", "--seed", "42", "--device", "cuda",
         "--out", str(result_path)], step29)

    teacher_json = teacher_results / "pretrain.json"
    if teacher_json.exists():
        shutil.copy(teacher_json, step29 / "results" / "e2_retest_teacher.json")
    if result_path.exists():
        print(result_path.read_text(encoding="utf-8")[:4000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
