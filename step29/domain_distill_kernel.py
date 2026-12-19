#!/usr/bin/env python3
"""#21 domain distillation on Kaggle T4: IMDb + WikiText-103, shared tokenizer."""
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
REPO = WORK / "domain_repo"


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
    probes = ("step29/domain_corpus.py", "step29/domain_distill.py",
              "step29/distill.py", "step29/e2_retest_v2.py",
              "step18/build_corpus.py", "step12/train_pretrain.py",
              "step12/tokenizer.py", "step12/model.py")
    fingerprints = {
        probe: (hashlib.sha256((Path(repo) / probe).read_bytes()).hexdigest()[:10]
                if (Path(repo) / probe).exists() else "missing")
        for probe in probes
    }
    print("[fingerprints]", json.dumps(fingerprints, indent=2), flush=True)

    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(repo, REPO, symlinks=True)
    step12 = REPO / "step12"
    step18 = REPO / "step18"
    step29 = REPO / "step29"

    if importlib.util.find_spec("datasets") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "datasets"], WORK)

    data_dir = WORK / "domain_data"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    domain_dir = data_dir / "imdb"
    general_dir = data_dir / "wikitext"
    run([sys.executable, "domain_corpus.py", "--out-dir", str(domain_dir),
         "--train-chars", "8800000", "--dev-chars", "400000",
         "--test-chars", "400000", "--seed", "42"], step29)
    run([sys.executable, "build_corpus.py", "--source", "hf",
         "--hf-config", "wikitext-103-raw-v1",
         "--chars", "8800000", "--dev-chars", "400000", "--test-chars", "400000",
         "--seed", "42", "--out-dir", str(general_dir),
         "--name", "wikitext103_general"], step18)

    shared_train = data_dir / "shared_train.txt"
    with shared_train.open("wb") as out:
        for part in (domain_dir / "train.txt", general_dir / "train.txt"):
            with part.open("rb") as src:
                shutil.copyfileobj(src, out)
    tokenizer_path = data_dir / "tokenizer.json"
    run([sys.executable, "tokenizer.py", "--corpus", str(shared_train),
         "--vocab-size", "1024", "--mode", "char", "--out", str(tokenizer_path)],
        step12)

    # train_pretrain.py reads step12/data/{train,val}.txt + tokenizer.json.
    # val.txt is domain dev; no test file is copied here.
    s12data = step12 / "data"
    if s12data.exists():
        shutil.rmtree(s12data)
    s12data.mkdir(parents=True, exist_ok=True)
    shutil.copy2(domain_dir / "train.txt", s12data / "train.txt")
    shutil.copy2(domain_dir / "dev.txt", s12data / "val.txt")
    shutil.copy2(tokenizer_path, s12data / "tokenizer.json")

    out_dir = WORK / "domain_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = step29 / "results" / "domain_distill.json"
    if result_path.exists():
        result_path.unlink()

    run([sys.executable, str(step29 / "domain_distill.py"),
         "--domain-train", str(domain_dir / "train.txt"),
         "--domain-dev", str(domain_dir / "dev.txt"),
         "--domain-test", str(domain_dir / "test.txt"),
         "--general-train", str(general_dir / "train.txt"),
         "--general-dev", str(general_dir / "dev.txt"),
         "--general-test", str(general_dir / "test.txt"),
         "--tokenizer", str(tokenizer_path),
         "--step12-dir", str(step12),
         "--teacher-dir", str(out_dir / "teacher_out"),
         "--steps", "1000", "--batch-size", "8", "--seq-len", "128",
         "--lr", "3e-4", "--alpha", "0.5", "--temperature", "2.0",
         "--seeds", "42", "43", "44", "--dev-every", "200",
         "--device", "cuda", "--out", str(result_path)], step29)

    if not result_path.exists():
        raise SystemExit("[fail] domain_distill.json missing")

    domain_stats = json.loads((domain_dir / "corpus_stats.json").read_text(encoding="utf-8"))
    general_stats = json.loads((general_dir / "corpus_stats.json").read_text(encoding="utf-8"))
    provenance = {
        "fingerprints": fingerprints,
        "repo_version": ((REPO / "VERSION").read_text(encoding="utf-8").strip()
                         if (REPO / "VERSION").exists() else "unknown"),
        "corpus_stats": {"domain": domain_stats, "general": general_stats},
        "sha256": {
            "domain/train.txt": sha256_file(domain_dir / "train.txt"),
            "domain/dev.txt": sha256_file(domain_dir / "dev.txt"),
            "domain/test.txt": sha256_file(domain_dir / "test.txt"),
            "general/train.txt": sha256_file(general_dir / "train.txt"),
            "general/dev.txt": sha256_file(general_dir / "dev.txt"),
            "general/test.txt": sha256_file(general_dir / "test.txt"),
            "tokenizer.json": sha256_file(tokenizer_path),
            "shared_train.txt": sha256_file(shared_train),
        },
        "command_teacher": {
            "preset": "small", "max_steps": 1200, "batch_size": 16,
            "grad_accum": 1, "seq_len": 256, "lr": 3e-4, "seed": 42,
            "checkpoint_selection": "domain dev best.pt",
        },
        "command_students": {
            "steps": 1000, "batch_size": 8, "seq_len": 128, "lr": 3e-4,
            "seeds": [42, 43, 44], "alpha": 0.5, "temperature": 2.0,
            "arms": ["domain_base", "domain_kd", "general_base"],
            "dev_every": 200,
        },
    }
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["provenance"] = provenance
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    prov_path = step29 / "results" / "domain_distill_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    teacher_json = out_dir / "teacher_out" / "teacher_results" / "pretrain.json"
    if teacher_json.exists():
        shutil.copy2(teacher_json, step29 / "results" / "domain_distill_teacher.json")
    print("[result]", json.dumps({
        "verdict": payload.get("verdict"),
        "H1": payload.get("hypotheses", {}).get("H1_domain_kd_vs_domain_base", {}).get("verdict"),
        "H2": payload.get("hypotheses", {}).get("H2_domain_kd_vs_general_base", {}).get("verdict"),
        "ppl": payload.get("ppl"),
        "seconds": payload.get("seconds"),
    }, ensure_ascii=False, indent=2)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
