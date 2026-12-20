#!/usr/bin/env python3
"""#21d Late-Replay mixed domain distillation on Kaggle T4 + full verifiable data package."""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "replay_late_repo"
KERNEL_SLUG = "waynechun/torch-ai-tutor-domain-replay-late"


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
    probes = ("step29/domain_replay_late.py", "step29/domain_replay_late_kernel.py",
              "step29/domain_corpus.py", "step29/domain_distill.py",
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

    data_dir = WORK / "replay_late_data"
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

    # Compare all data hashes against #21 provenance BEFORE any training/eval.
    expected_path = REPO / "step29" / "results" / "domain_distill_provenance.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    actual_sha = {
        "domain/train.txt": sha256_file(domain_dir / "train.txt"),
        "domain/dev.txt": sha256_file(domain_dir / "dev.txt"),
        "domain/test.txt": sha256_file(domain_dir / "test.txt"),
        "general/train.txt": sha256_file(general_dir / "train.txt"),
        "general/dev.txt": sha256_file(general_dir / "dev.txt"),
        "general/test.txt": sha256_file(general_dir / "test.txt"),
        "tokenizer.json": sha256_file(tokenizer_path),
        "shared_train.txt": sha256_file(shared_train),
    }
    expected_sha = expected.get("sha256", {})
    mismatches = {
        key: {"expected": expected_sha.get(key), "actual": value}
        for key, value in actual_sha.items()
        if expected_sha.get(key) != value
    }
    data_match = {
        "source": "step29/results/domain_distill_provenance.json",
        "keys": list(actual_sha),
        "all_match": not mismatches,
        "mismatches": mismatches,
    }
    result_path = step29 / "results" / "domain_replay_late.json"
    if result_path.exists():
        result_path.unlink()
    if mismatches:
        payload = {"experiment": "#21d-domain-distillation-replay-late",
                   "verdict": "data_mismatch", "data_match": data_match,
                   "fingerprints": fingerprints}
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print("[fail] data_mismatch", json.dumps(mismatches, indent=2), flush=True)
        return 0

    # train_pretrain.py reads step12/data/{train,val}.txt + tokenizer.json.
    # val.txt = domain dev; no test file is copied.
    s12data = step12 / "data"
    if s12data.exists():
        shutil.rmtree(s12data)
    s12data.mkdir(parents=True, exist_ok=True)
    shutil.copy2(domain_dir / "train.txt", s12data / "train.txt")
    shutil.copy2(domain_dir / "dev.txt", s12data / "val.txt")
    shutil.copy2(tokenizer_path, s12data / "tokenizer.json")

    out_dir = WORK / "domain_replay_late_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    blocks_path = step29 / "results" / "domain_replay_late_blocks.npz"

    run([sys.executable, str(step29 / "domain_replay_late.py"),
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
         "--device", "cuda", "--out", str(result_path),
         "--blocks-out", str(blocks_path),
         "--checkpoint-dir", str(ckpt_dir)], step29)

    if not result_path.exists():
        raise SystemExit("[fail] domain_replay_late.json missing")
    payload = json.loads(result_path.read_text(encoding="utf-8"))

    teacher_json = out_dir / "teacher_out" / "teacher_results" / "pretrain.json"
    if teacher_json.exists():
        shutil.copy2(teacher_json,
                     step29 / "results" / "domain_replay_late_teacher.json")

    checkpoint_hashes = {}
    if ckpt_dir.exists():
        for path in sorted(ckpt_dir.rglob("*.pt")):
            checkpoint_hashes[str(path.relative_to(ckpt_dir))] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    blocks_sha = sha256_file(blocks_path) if blocks_path.exists() else None
    domain_stats = json.loads((domain_dir / "corpus_stats.json").read_text(encoding="utf-8"))
    general_stats = json.loads((general_dir / "corpus_stats.json").read_text(encoding="utf-8"))
    provenance = {
        "fingerprints": fingerprints,
        "repo_version": ((REPO / "VERSION").read_text(encoding="utf-8").strip()
                         if (REPO / "VERSION").exists() else "unknown"),
        "corpus_stats": {"domain": domain_stats, "general": general_stats},
        "sha256": actual_sha,
        "data_match": data_match,
        "command_teacher": {
            "preset": "small", "max_steps": 1200, "batch_size": 16,
            "grad_accum": 1, "seq_len": 256, "lr": 3e-4, "seed": 42,
            "checkpoint_selection": "domain dev best.pt",
        },
        "command_students": {
            "steps": 1000, "batch_size": 8, "seq_len": 128, "lr": 3e-4,
            "seeds": [42, 43, 44], "alpha": 0.5, "temperature": 2.0,
            "arms": ["domain_base", "domain_kd", "replay_kd", "general_base"],
            "replay": {"ratio": "10% total (late)", "every": 5, "start_step": 500,
                       "domain_rng": "Random(seed)", "general_rng": "Random(seed+10000)",
                       "general_loss": "CE only"},
            "dev_every": 200,
        },
        "artifacts": {
            "blocks_npz": {"file": "domain_replay_late_blocks.npz", "sha256": blocks_sha,
                           "bytes": blocks_path.stat().st_size if blocks_path.exists() else 0},
            "checkpoints": checkpoint_hashes,
        },
    }
    cuda_name = None
    cuda_version = None
    try:
        import torch
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            cuda_name = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover - environment info only
        pass
    manifest = {
        "kernel_slug": KERNEL_SLUG,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": getattr(torch, "__version__", None) if "torch" in locals() else None,
        "cuda_version": cuda_version,
        "cuda_device": cuda_name,
        "commands": [
            "build domain IMDb corpus (seed 42, 8.8M/0.4M/0.4M)",
            "build WikiText-103 general corpus (seed 42, 8.8M/0.4M/0.4M)",
            "train shared char tokenizer on domain train + general train",
            "validate 8 data SHA256 against #21 provenance",
            "domain_replay_late.py: 4 arms x 3 seeds + teacher gate, late replay schedule",
        ],
        "result_verdict": payload.get("verdict"),
        "blocks_file": "domain_replay_late_blocks.npz",
        "blocks_sha256": blocks_sha,
        "checkpoints_dir": "domain_replay_late_out/checkpoints",
        "checkpoints": checkpoint_hashes,
        "targeted_hypotheses": ["benefit (forgetting relief)", "retention (domain gain)"],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload["data_match"] = data_match
    payload["provenance"] = provenance
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    (step29 / "results" / "domain_replay_late_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (step29 / "results" / "domain_replay_late_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[result]", json.dumps({
        "verdict": payload.get("verdict"),
        "benefit": payload.get("benefit", {}).get("delta"),
        "benefit_passed": payload.get("benefit", {}).get("passed"),
        "retention": payload.get("retention", {}).get("delta"),
        "retention_passed": payload.get("retention", {}).get("passed"),
        "gap_domain": payload.get("benefit", {}).get("gap_domain"),
        "gap_replay": payload.get("benefit", {}).get("gap_replay"),
        "ppl": payload.get("ppl"),
        "seconds": payload.get("seconds"),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
