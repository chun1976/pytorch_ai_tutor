#!/usr/bin/env python3
"""E2 retest v2 on Kaggle T4: tri-split WikiText-103, teacher gate, 3 seeds."""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "e2v2_repo"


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    repo = find_repo()
    fingerprints = {}
    for probe in ("step29/e2_retest_v2.py", "step29/distill.py",
                  "step18/build_corpus.py", "step12/train_pretrain.py",
                  "step12/tokenizer.py", "step12/model.py"):
        target = Path(repo) / probe
        fingerprints[probe] = (
            hashlib.sha256(target.read_bytes()).hexdigest()[:10]
            if target.exists() else "missing"
        )
    print("[fingerprints]", json.dumps(fingerprints, indent=2), flush=True)

    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(repo, REPO, symlinks=True)
    step12 = REPO / "step12"
    step29 = REPO / "step29"
    step18 = REPO / "step18"

    if importlib.util.find_spec("datasets") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "datasets"], WORK)

    work_data = WORK / "e2v2_data"
    if work_data.exists():
        shutil.rmtree(work_data)
    run([sys.executable, "build_corpus.py",
         "--source", "hf", "--hf-config", "wikitext-103-raw-v1",
         "--chars", "8800000", "--dev-chars", "400000", "--test-chars", "400000",
         "--seed", "42", "--out-dir", str(work_data),
         "--name", "wikitext103_e2v2"], step18)

    run([sys.executable, "tokenizer.py",
         "--corpus", str(work_data / "train.txt"),
         "--vocab-size", "1024", "--mode", "char",
         "--out", str(work_data / "tokenizer.json")], step12)

    # train_pretrain.py reads step12/data/{train,val}.txt + tokenizer.json.
    # val.txt is the dev split; test.txt is never copied here.
    data_dir = step12 / "data"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(work_data / "train.txt", data_dir / "train.txt")
    shutil.copy2(work_data / "dev.txt", data_dir / "val.txt")
    shutil.copy2(work_data / "tokenizer.json", data_dir / "tokenizer.json")

    corpus_stats = json.loads((work_data / "corpus_stats.json").read_text(encoding="utf-8"))
    provenance = {
        "fingerprints": fingerprints,
        "repo_version": (REPO / "VERSION").read_text(encoding="utf-8").strip()
        if (REPO / "VERSION").exists() else "unknown",
        "corpus_stats": corpus_stats,
        "sha256": {
            name: sha256_file(work_data / name)
            for name in ("train.txt", "dev.txt", "test.txt", "tokenizer.json")
        },
        "command_teacher": {
            "preset": "small", "max_steps": 1200, "batch_size": 16,
            "grad_accum": 1, "seq_len": 256, "lr": 3e-4, "seed": 42,
            "checkpoint_selection": "dev best.pt",
        },
        "command_students": {
            "steps": 1000, "batch_size": 8, "seq_len": 128, "lr": 3e-4,
            "seeds": [42, 43, 44], "alpha": 0.5, "temperature": 2.0,
            "baseline_alpha": 1.0, "dev_every": 200,
        },
    }
    out_dir = WORK / "e2v2_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = step29 / "results" / "e2_retest_v2.json"
    if result_path.exists():
        result_path.unlink()

    run([sys.executable, str(step29 / "e2_retest_v2.py"),
         "--train", str(work_data / "train.txt"),
         "--dev", str(work_data / "dev.txt"),
         "--test", str(work_data / "test.txt"),
         "--tokenizer", str(work_data / "tokenizer.json"),
         "--step12-dir", str(step12),
         "--teacher-dir", str(out_dir / "teacher_out"),
         "--steps", "1000", "--batch-size", "8", "--seq-len", "128",
         "--lr", "3e-4", "--alpha", "0.5", "--temperature", "2.0",
         "--seeds", "42", "43", "44", "--dev-every", "200",
         "--device", "cuda", "--out", str(result_path)], step29)

    if not result_path.exists():
        raise SystemExit("[fail] e2_retest_v2.json missing")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["provenance"] = provenance
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    prov_path = step29 / "results" / "e2_retest_v2_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    teacher_json = out_dir / "teacher_out" / "teacher_results" / "pretrain.json"
    if teacher_json.exists():
        shutil.copy2(teacher_json, step29 / "results" / "e2_retest_v2_teacher.json")
    print("[result]", json.dumps(
        {k: payload.get(k) for k in ("verdict", "gate_passed", "ppl", "gate")},
        ensure_ascii=False, indent=2)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
