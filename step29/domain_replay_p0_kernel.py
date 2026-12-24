#!/usr/bin/env python3
"""P0-followup intermediate-checkpoint Test Pareto on Kaggle T4 (not yet run).

Protocol: docs/research/p0-intermediate-checkpoint-preregistration.md (FROZEN 2026-12-25).
Requires frozen teacher checkpoints staged under /kaggle/input/**/p0_teachers/{config}/seed42_best.pt
(for uniform20 / uniform10 / late10), plus the repo's three baseline block files.
"""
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
REPO = WORK / "p0_repo"
KERNEL_SLUG = "waynechun/torch-ai-tutor-domain-replay-p0"

TEACHERS = {
    "uniform20": "d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98",
    "uniform10": "6e2d64e65aa8a102b0d1b66166876d7e575713fb722cbf8f285376d60defa9b7",
    "late10": "d4c72a27b36c30370df3e419692c29b098d09dcea7c34f6d2a21f1811041aee1",
}
BASELINES = {
    "domain_replay_blocks.npz": "a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855",
    "domain_replay_10_blocks.npz": "395351c2d947e9b00fee0880a6ff37822e1f71efe94aa9c6523f48f68f27356d",
    "domain_replay_late_blocks.npz": "d78f7b560a4a61dbd83d1e2013be70934d446c2ba4488c6c56e5bb971c2097b7",
}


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


def find_teacher(config: str, timeout_s: int = 60) -> Path | None:
    deadline = time.time() + timeout_s
    patterns = [
        f"/kaggle/input/**/p0_teachers/{config}/seed42_best.pt",
        f"/kaggle/input/**/{config}/seed42_best.pt",
        f"/kaggle/input/**/{config}/teacher/seed42_best.pt",
    ]
    while True:
        for pattern in patterns:
            hits = glob.glob(pattern, recursive=True)
            if hits:
                return Path(max(hits, key=lambda hit: os.path.getmtime(hit)))
        if time.time() > deadline:
            return None
        time.sleep(10)


def main() -> int:
    repo = find_repo()
    probes = (
        "step29/domain_replay_p0.py", "step29/domain_replay_p0_kernel.py",
        "step29/verify_p0_intermediate.py", "step29/domain_corpus.py",
        "step29/domain_distill.py", "step29/distill.py", "step29/e2_retest_v2.py",
        "step18/build_corpus.py", "step12/train_pretrain.py",
        "step12/tokenizer.py", "step12/model.py",
    )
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
    results_dir = step29 / "results"
    result_path = results_dir / "p0_intermediate.json"

    def fail(verdict: str, reason: str, extra: dict | None = None) -> int:
        payload = {"experiment": "P0-followup-intermediate-checkpoints",
                   "verdict": verdict, "reason": reason, "fingerprints": fingerprints}
        if extra:
            payload.update(extra)
        results_dir.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print("[fail]", verdict, reason, flush=True)
        return 0

    for name, expected in BASELINES.items():
        path = results_dir / name
        if not path.exists() or sha256_file(path) != expected:
            return fail("integrity_failed", f"baseline blocks missing/SHA mismatch: {name}")

    teacher_files = {}
    for cfg, expected in TEACHERS.items():
        path = find_teacher(cfg)
        if path is None:
            return fail("integrity_failed", f"missing frozen teacher for {cfg}")
        if sha256_file(path) != expected:
            return fail("integrity_failed", f"teacher SHA mismatch for {cfg}")
        teacher_files[cfg] = path

    if importlib.util.find_spec("datasets") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "datasets"], WORK)

    data_dir = WORK / "p0_data"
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

    out_dir = WORK / "domain_replay_p0_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    blocks_path = results_dir / "p0_intermediate_blocks.npz"
    run([
        sys.executable, str(step29 / "domain_replay_p0.py"),
        "--domain-train", str(domain_dir / "train.txt"),
        "--domain-dev", str(domain_dir / "dev.txt"),
        "--domain-test", str(domain_dir / "test.txt"),
        "--general-train", str(general_dir / "train.txt"),
        "--general-dev", str(general_dir / "dev.txt"),
        "--general-test", str(general_dir / "test.txt"),
        "--shared-train", str(shared_train),
        "--tokenizer", str(tokenizer_path),
        "--teacher-uniform20", str(teacher_files["uniform20"]),
        "--teacher-uniform10", str(teacher_files["uniform10"]),
        "--teacher-late10", str(teacher_files["late10"]),
        "--baseline-dir", str(results_dir),
        "--steps", "1000",
        "--checkpoint-steps", "200", "400", "600", "800", "1000",
        "--batch-size", "8", "--seq-len", "128", "--lr", "3e-4",
        "--alpha", "0.5", "--temperature", "2.0",
        "--seeds", "42", "43", "44", "--eval-batch-size", "32",
        "--device", "cuda", "--out", str(result_path),
        "--blocks-out", str(blocks_path), "--checkpoint-dir", str(ckpt_dir),
    ], step29)
    if not result_path.exists():
        raise SystemExit("[fail] p0_intermediate.json missing")
    payload = json.loads(result_path.read_text(encoding="utf-8"))

    checkpoint_hashes = {}
    if ckpt_dir.exists():
        for path in sorted(ckpt_dir.rglob("*.pt")):
            checkpoint_hashes[str(path.relative_to(ckpt_dir))] = {
                "sha256": sha256_file(path), "bytes": path.stat().st_size}
    blocks_sha = sha256_file(blocks_path) if blocks_path.exists() else None
    provenance = {
        "fingerprints": fingerprints,
        "repo_version": ((REPO / "VERSION").read_text(encoding="utf-8").strip()
                         if (REPO / "VERSION").exists() else "unknown"),
        "data_match": {"all_match": payload.get("data_match", {}).get("all_match") is True},
        "sha256": payload.get("data_sha256", {}),
        "teachers": payload.get("teachers", {}),
        "baseline_sha256": payload.get("baseline_sha256", {}),
        "artifacts": {
            "blocks_npz": {"file": "p0_intermediate_blocks.npz",
                           "sha256": blocks_sha,
                           "bytes": blocks_path.stat().st_size if blocks_path.exists() else 0},
            "checkpoints": checkpoint_hashes,
        },
        "commands": {
            "protocol": "docs/research/p0-intermediate-checkpoint-preregistration.md",
            "configs": ["uniform20", "uniform10", "late10"],
            "seeds": [42, 43, 44],
            "checkpoint_steps": [200, 400, 600, 800, 1000],
        },
    }
    prov_path = results_dir / "p0_intermediate_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    payload["provenance"] = provenance
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")

    verify_cmd = [sys.executable, str(step29 / "verify_p0_intermediate.py"),
                  "--result", str(result_path), "--blocks", str(blocks_path),
                  "--baseline-dir", str(results_dir),
                  "--provenance", str(prov_path), "--check-fingerprints"]
    vproc = subprocess.run(verify_cmd, cwd=str(step29), capture_output=True,
                           text=True, check=False)
    verify_path = results_dir / "p0_intermediate_verify.json"
    try:
        verify_payload = json.loads(vproc.stdout)
    except Exception:
        verify_payload = {"ok": False, "stdout": vproc.stdout, "stderr": vproc.stderr}
    verify_payload["returncode"] = vproc.returncode
    verify_path.write_text(json.dumps(verify_payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")

    cuda_device = None
    try:
        import torch
        if torch.cuda.is_available():
            cuda_device = torch.cuda.get_device_name(0)
    except Exception:
        pass
    manifest = {
        "kernel_slug": KERNEL_SLUG,
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_device": cuda_device,
        "result_verdict": payload.get("verdict"),
        "hypotheses": payload.get("hypotheses"),
        "verification_ok": bool(verify_payload.get("ok")),
        "blocks_file": "p0_intermediate_blocks.npz",
        "blocks_sha256": blocks_sha,
        "checkpoints_dir": "domain_replay_p0_out/checkpoints",
        "checkpoints": checkpoint_hashes,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (results_dir / "p0_intermediate_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[result]", json.dumps({
        "verdict": payload.get("verdict"),
        "hypotheses": payload.get("hypotheses"),
        "reproduction": payload.get("reproduction", {}).get("passed"),
        "verify_ok": bool(verify_payload.get("ok")),
        "seconds": payload.get("seconds"),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
