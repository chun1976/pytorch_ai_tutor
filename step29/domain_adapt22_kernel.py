#!/usr/bin/env python3
"""#22 Parameter-Isolated Domain Adaptation on Kaggle T4 (frozen base + LoRA).

NOTE: not run until protocol freeze + implementation review + explicit GPU authorization.
Requires frozen #21b base/teacher checkpoints staged under /kaggle/input/**/adapt22_checkpoints/.
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "adapt22_repo"
KERNEL_SLUG = "waynechun/torch-ai-tutor-domain-adapt22"

EXPECTED_BASE_SHA = {
    "42": "1f59b382abd7622929d6ad5edefdaec77d5c9000e83e87a1c463c07663241295",
    "43": "d262da52875ff1b0d6b275797df8c0179619c9a1f95845b000fb4a6f2432ce57",
    "44": "c7eda5ef87ed1632285d6c99f740de5e5a60ab7963779870f0fd56ef738d1665",
}
EXPECTED_TEACHER_SHA = "d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98"
EXPECTED_BASELINE_BLOCKS_SHA = "a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855"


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


def find_checkpoint(pattern: str, timeout_s: int = 60) -> Path | None:
    deadline = time.time() + timeout_s
    while True:
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return Path(max(hits, key=lambda hit: os.path.getmtime(hit)))
        if time.time() > deadline:
            return None
        time.sleep(10)


def main() -> int:
    repo = find_repo()
    probes = ("step29/domain_adapt22.py", "step29/domain_adapt22_kernel.py",
              "step29/verify_domain_adaptation22.py", "step29/domain_corpus.py",
              "step29/domain_distill.py", "step29/distill.py", "step29/e2_retest_v2.py",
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
    step12, step18, step29 = REPO / "step12", REPO / "step18", REPO / "step29"
    result_path = step29 / "results" / "domain_adapt22.json"

    def fail(verdict: str, reason: str, extra: dict | None = None) -> int:
        payload = {"experiment": "#22-parameter-isolated-domain-adaptation",
                   "verdict": verdict, "reason": reason, "fingerprints": fingerprints}
        if extra:
            payload.update(extra)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print("[fail]", verdict, reason, flush=True)
        return 0

    # Locate and verify frozen #21b base/teacher checkpoints.
    base_files = {}
    for seed, expected in EXPECTED_BASE_SHA.items():
        path = find_checkpoint(f"/kaggle/input/**/adapt22_checkpoints/general_base/seed{seed}.pt")
        if path is None:
            path = find_checkpoint(f"/kaggle/input/**/general_base/seed{seed}.pt")
        if path is None:
            return fail("integrity_failed", f"missing frozen base checkpoint seed{seed}")
        actual = sha256_file(path)
        if actual != expected:
            return fail("integrity_failed",
                        f"base checkpoint SHA mismatch seed{seed}: {actual} != {expected}")
        base_files[seed] = path
    teacher_src = find_checkpoint(
        "/kaggle/input/**/adapt22_checkpoints/teacher/seed42_best.pt")
    if teacher_src is None:
        teacher_src = find_checkpoint("/kaggle/input/**/teacher/seed42_best.pt")
    if teacher_src is None:
        return fail("integrity_failed", "missing frozen teacher checkpoint")
    if sha256_file(teacher_src) != EXPECTED_TEACHER_SHA:
        return fail("integrity_failed", "teacher checkpoint SHA mismatch")
    baseline_blocks = step29 / "results" / "domain_replay_blocks.npz"
    if not baseline_blocks.exists() or sha256_file(baseline_blocks) != EXPECTED_BASELINE_BLOCKS_SHA:
        return fail("integrity_failed", "baseline #21b blocks missing or SHA mismatch")

    if importlib.util.find_spec("datasets") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "datasets"], WORK)

    data_dir = WORK / "adapt22_data"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    domain_dir, general_dir = data_dir / "imdb", data_dir / "wikitext"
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

    expected = json.loads((REPO / "step29" / "results" / "domain_distill_provenance.json")
                          .read_text(encoding="utf-8"))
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
    mismatches = {k: {"expected": expected_sha.get(k), "actual": v}
                  for k, v in actual_sha.items() if expected_sha.get(k) != v}
    data_match = {"source": "step29/results/domain_distill_provenance.json",
                  "all_match": not mismatches, "mismatches": mismatches}
    if mismatches:
        return fail("integrity_failed", "data SHA mismatch", {"data_match": data_match})

    inputs_dir = WORK / "adapt22_inputs"
    if inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    (inputs_dir / "base").mkdir(parents=True, exist_ok=True)
    for seed, path in base_files.items():
        shutil.copy2(path, inputs_dir / "base" / f"seed{seed}.pt")
    shutil.copy2(teacher_src, inputs_dir / "teacher.pt")

    out_dir = WORK / "domain_adapt22_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    blocks_path = step29 / "results" / "domain_adapt22_blocks.npz"
    run([sys.executable, str(step29 / "domain_adapt22.py"),
         "--base-dir", str(inputs_dir / "base"),
         "--teacher", str(inputs_dir / "teacher.pt"),
         "--tokenizer", str(tokenizer_path),
         "--domain-train", str(domain_dir / "train.txt"),
         "--domain-dev", str(domain_dir / "dev.txt"),
         "--domain-test", str(domain_dir / "test.txt"),
         "--general-dev", str(general_dir / "dev.txt"),
         "--general-test", str(general_dir / "test.txt"),
         "--baseline-blocks", str(baseline_blocks),
         "--steps", "1000", "--batch-size", "8", "--seq-len", "128",
         "--lr", "3e-4", "--alpha", "0.5", "--temperature", "2.0",
         "--lora-rank", "4", "--lora-alpha", "8.0", "--lora-dropout", "0.1",
         "--seeds", "42", "43", "44", "--dev-every", "200",
         "--device", "cuda", "--out", str(result_path),
         "--blocks-out", str(blocks_path), "--checkpoint-dir", str(ckpt_dir)], step29)

    if not result_path.exists():
        raise SystemExit("[fail] domain_adapt22.json missing")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    checkpoint_hashes = {}
    if ckpt_dir.exists():
        for path in sorted(ckpt_dir.glob("*.pt")):
            checkpoint_hashes[path.name] = {
                "sha256": sha256_file(path), "bytes": path.stat().st_size}
    blocks_sha = sha256_file(blocks_path) if blocks_path.exists() else None
    provenance = {
        "fingerprints": fingerprints,
        "repo_version": ((REPO / "VERSION").read_text(encoding="utf-8").strip()
                         if (REPO / "VERSION").exists() else "unknown"),
        "corpus_stats": {
            "domain": json.loads((domain_dir / "corpus_stats.json").read_text(encoding="utf-8")),
            "general": json.loads((general_dir / "corpus_stats.json").read_text(encoding="utf-8")),
        },
        "sha256": actual_sha,
        "data_match": data_match,
        "base_checkpoints": {seed: {"sha256": EXPECTED_BASE_SHA[seed],
                                    "bytes": (inputs_dir / "base" / f"seed{seed}.pt").stat().st_size}
                             for seed in EXPECTED_BASE_SHA},
        "teacher_checkpoint": {"sha256": EXPECTED_TEACHER_SHA,
                               "bytes": (inputs_dir / "teacher.pt").stat().st_size},
        "artifacts": {
            "blocks_npz": {"file": "domain_adapt22_blocks.npz",
                           "sha256": blocks_sha,
                           "bytes": blocks_path.stat().st_size if blocks_path.exists() else 0},
            "checkpoints": checkpoint_hashes,
        },
        "commands": {
            "protocol": "docs/research/domain-adaptation-22-preregistration.md",
            "lora": {"targets": ["W_q", "W_k", "W_v"], "rank": 4, "alpha": 8.0,
                     "dropout": 0.1},
            "training": {"steps": 1000, "batch_size": 8, "seq_len": 128,
                         "lr": 3e-4, "alpha": 0.5, "temperature": 2.0,
                         "seeds": [42, 43, 44]},
        },
    }
    cuda_name = cuda_version = torch_version = None
    try:
        import torch
        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            cuda_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    manifest = {
        "kernel_slug": KERNEL_SLUG,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cuda_device": cuda_name,
        "result_verdict": payload.get("verdict"),
        "blocks_file": "domain_adapt22_blocks.npz",
        "blocks_sha256": blocks_sha,
        "checkpoints_dir": "domain_adapt22_out/checkpoints",
        "checkpoints": checkpoint_hashes,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload["data_match"] = data_match
    payload["provenance"] = provenance
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    (step29 / "results" / "domain_adapt22_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (step29 / "results" / "domain_adapt22_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[result]", json.dumps({
        "verdict": payload.get("verdict"),
        "manipulation": payload.get("manipulation"),
        "benefit": (payload.get("benefit") or {}).get("delta"),
        "retention": (payload.get("retention") or {}).get("delta"),
        "interference": ((payload.get("interference") or {}).get("general") or {}),
        "seconds": payload.get("seconds"),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
