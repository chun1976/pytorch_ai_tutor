#!/usr/bin/env python3
"""#22 Parameter-Isolated Domain Adaptation on Kaggle T4 (frozen base + LoRA).

NOTE: not run until protocol freeze + implementation review + explicit GPU authorization.
Requires frozen #21b base/teacher checkpoints staged under /kaggle/input/**/adapt22_checkpoints/.

Executes the frozen experiment matrix in order:
  P1 main config seed42 (diagnostic + manipulation gate; failure stops)
  P2 rank/alpha capacity diagnostics seed42 (r=2,a=4 and r=8,a=16; does not change main verdict)
  P3 main config seeds 42/43/44 (final result)
  P4 package verification + provenance/manifest/checkpoints archive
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
REPO = WORK / "adapt22_repo"
KERNEL_SLUG = "waynechun/torch-ai-tutor-domain-adapt22"

EXPECTED_BASE_SHA = {
    "42": "1f59b382abd7622929d6ad5edefdaec77d5c9000e83e87a1c463c07663241295",
    "43": "d262da52875ff1b0d6b275797df8c0179619c9a1f95845b000fb4a6f2432ce57",
    "44": "c7eda5ef87ed1632285d6c99f740de5e5a60ab7963779870f0fd56ef738d1665",
}
EXPECTED_TEACHER_SHA = "d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98"
EXPECTED_BASELINE_BLOCKS_SHA = "a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855"
MAIN_LORA = {"rank": 4, "alpha": 8.0, "dropout": 0.1,
             "targets": ["W_q", "W_k", "W_v"]}
P2_CONFIGS = (
    {"name": "r2a4", "rank": 2, "alpha": 4.0},
    {"name": "r8a16", "rank": 8, "alpha": 16.0},
)
STAGE_SEEDS = {"P1": [42], "P2": [42], "P3": [42, 43, 44]}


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


def hash_checkpoints(ckpt_dir: Path) -> dict:
    hashes = {}
    if ckpt_dir.exists():
        for path in sorted(ckpt_dir.glob("*.pt")):
            hashes[path.name] = {"sha256": sha256_file(path),
                                 "bytes": path.stat().st_size}
    return hashes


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
    results_dir = step29 / "results"
    result_path = results_dir / "domain_adapt22.json"
    sys.path.insert(0, str(step29))
    from domain_adapt22 import stage_passed  # noqa: E402

    def fail(verdict: str, reason: str, extra: dict | None = None) -> int:
        payload = {"experiment": "#22-parameter-isolated-domain-adaptation",
                   "verdict": verdict, "reason": reason, "fingerprints": fingerprints}
        if extra:
            payload.update(extra)
        results_dir.mkdir(parents=True, exist_ok=True)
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
    baseline_blocks = results_dir / "domain_replay_blocks.npz"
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

    expected = json.loads((results_dir / "domain_distill_provenance.json")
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
    common = [
        "--base-dir", str(inputs_dir / "base"),
        "--teacher", str(inputs_dir / "teacher.pt"),
        "--tokenizer", str(tokenizer_path),
        "--domain-train", str(domain_dir / "train.txt"),
        "--domain-dev", str(domain_dir / "dev.txt"),
        "--domain-test", str(domain_dir / "test.txt"),
        "--general-train", str(general_dir / "train.txt"),
        "--general-dev", str(general_dir / "dev.txt"),
        "--general-test", str(general_dir / "test.txt"),
        "--shared-train", str(shared_train),
        "--baseline-blocks", str(baseline_blocks),
        "--steps", "1000", "--batch-size", "8", "--seq-len", "128",
        "--lr", "3e-4", "--alpha", "0.5", "--temperature", "2.0",
        "--lora-dropout", str(MAIN_LORA["dropout"]),
        "--targets", *MAIN_LORA["targets"],
        "--dev-every", "200", "--device", "cuda",
    ]

    def run_stage(stage: str, rank: int, alpha: float, label: str | None,
                  out_path: Path, blocks_path: Path, ckpt_dir: Path) -> int:
        cmd = [sys.executable, str(step29 / "domain_adapt22.py"),
               *common,
               "--stage", stage,
               "--seeds", *[str(s) for s in STAGE_SEEDS[stage]],
               "--lora-rank", str(rank), "--lora-alpha", str(alpha),
               "--out", str(out_path), "--blocks-out", str(blocks_path),
               "--checkpoint-dir", str(ckpt_dir)]
        if label:
            cmd += ["--diagnostic-label", label]
        print(f"[stage {stage}] rank={rank} alpha={alpha} label={label}", flush=True)
        proc = subprocess.run(cmd, cwd=str(step29), check=False)
        print(f"[stage {stage}] returncode={proc.returncode}", flush=True)
        return proc.returncode

    # ---------------- P1: single-seed manipulation gate ----------------
    p1_result = results_dir / "domain_adapt22_p1.json"
    p1_blocks = results_dir / "domain_adapt22_p1_blocks.npz"
    p1_ckpt_dir = out_dir / "checkpoints_p1"
    p1_rc = run_stage("P1", MAIN_LORA["rank"], MAIN_LORA["alpha"], None,
                      p1_result, p1_blocks, p1_ckpt_dir)
    p1_payload = (json.loads(p1_result.read_text(encoding="utf-8"))
                  if p1_result.exists() else None)
    if p1_rc != 0 or p1_payload is None or not stage_passed(p1_payload, "P1"):
        verdict = (p1_payload or {}).get("verdict")
        if verdict not in ("integrity_failed", "manipulation_failed"):
            verdict = "manipulation_failed"
        reason = (f"P1 gate failed: returncode={p1_rc} "
                  f"verdict={(p1_payload or {}).get('verdict')}")
        payload = {
            **(p1_payload or {}),
            "experiment": "#22-parameter-isolated-domain-adaptation",
            "verdict": verdict,
            "reason": reason,
            "stage_failed": "P1",
            "fingerprints": fingerprints,
            "data_match": data_match,
            "p1_result_file": p1_result.name if p1_result.exists() else None,
        }
        results_dir.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print("[fail] P1", json.dumps({
            "verdict": verdict, "reason": reason,
            "manipulation": payload.get("manipulation"),
        }, ensure_ascii=False), flush=True)
        return 0

    # ---------------- P2: rank/alpha capacity diagnostics ----------------
    p2_summary = {
        "stage": "P2",
        "seeds": STAGE_SEEDS["P2"],
        "does_not_change_main_config": True,
        "does_not_participate_in_main_verdict": True,
        "configs": [],
    }
    p2_artifacts: dict[str, dict] = {}
    for cfg in P2_CONFIGS:
        name = cfg["name"]
        p2_result = results_dir / f"domain_adapt22_p2_{name}.json"
        p2_blocks = results_dir / f"domain_adapt22_p2_{name}_blocks.npz"
        p2_ckpt_dir = out_dir / f"checkpoints_p2_{name}"
        rc = run_stage("P2", cfg["rank"], cfg["alpha"], name,
                       p2_result, p2_blocks, p2_ckpt_dir)
        payload = (json.loads(p2_result.read_text(encoding="utf-8"))
                   if p2_result.exists() else None)
        passed = bool(rc == 0 and payload is not None
                      and stage_passed(payload, "P2"))
        entry = {
            "name": name,
            "rank": cfg["rank"],
            "alpha": cfg["alpha"],
            "scale": cfg["alpha"] / cfg["rank"],
            "returncode": rc,
            "passed": passed,
            "verdict": (payload or {}).get("verdict"),
            "final_verdict_applicable": (payload or {}).get("final_verdict_applicable"),
            "manipulation": (payload or {}).get("manipulation"),
            "benefit": (payload or {}).get("benefit"),
            "retention": (payload or {}).get("retention"),
            "interference": (payload or {}).get("interference"),
            "ppl": (payload or {}).get("ppl"),
            "result_file": p2_result.name if p2_result.exists() else None,
            "blocks_file": p2_blocks.name if p2_blocks.exists() else None,
            "checkpoints_dir": f"domain_adapt22_out/checkpoints_p2_{name}",
        }
        p2_summary["configs"].append(entry)
        p2_artifacts[name] = {
            "result": ({"file": p2_result.name, "sha256": sha256_file(p2_result),
                        "bytes": p2_result.stat().st_size} if p2_result.exists() else None),
            "blocks": ({"file": p2_blocks.name, "sha256": sha256_file(p2_blocks),
                        "bytes": p2_blocks.stat().st_size} if p2_blocks.exists() else None),
            "checkpoints": hash_checkpoints(p2_ckpt_dir),
        }
    p2_summary_path = results_dir / "domain_adapt22_p2_summary.json"
    p2_summary_path.write_text(json.dumps(p2_summary, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")

    # ---------------- P3: main config full 3-seed run ----------------
    blocks_path = results_dir / "domain_adapt22_blocks.npz"
    ckpt_dir = out_dir / "checkpoints"
    p3_rc = run_stage("P3", MAIN_LORA["rank"], MAIN_LORA["alpha"], None,
                      result_path, blocks_path, ckpt_dir)
    if p3_rc != 0 or not result_path.exists():
        return fail("integrity_failed",
                    f"P3 main run failed: returncode={p3_rc}",
                    {"stage_failed": "P3", "data_match": data_match,
                     "fingerprints": fingerprints})
    payload = json.loads(result_path.read_text(encoding="utf-8"))

    checkpoint_hashes = hash_checkpoints(ckpt_dir)
    p1_artifacts = {
        "result": ({"file": p1_result.name, "sha256": sha256_file(p1_result),
                    "bytes": p1_result.stat().st_size} if p1_result.exists() else None),
        "blocks": ({"file": p1_blocks.name, "sha256": sha256_file(p1_blocks),
                    "bytes": p1_blocks.stat().st_size} if p1_blocks.exists() else None),
        "checkpoints": hash_checkpoints(p1_ckpt_dir),
    }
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
            "p1_diagnostic": p1_artifacts,
            "p2_diagnostics": {
                "summary": {"file": p2_summary_path.name,
                            "sha256": sha256_file(p2_summary_path),
                            "bytes": p2_summary_path.stat().st_size},
                "configs": p2_artifacts,
            },
        },
        "commands": {
            "protocol": "docs/research/domain-adaptation-22-preregistration.md",
            "lora": {"targets": MAIN_LORA["targets"], "rank": MAIN_LORA["rank"],
                     "alpha": MAIN_LORA["alpha"], "dropout": MAIN_LORA["dropout"],
                     "init_rng": "torch.manual_seed(seed) before inject_lora",
                     "A_init": "kaiming_uniform_(a=sqrt(5))", "B_init": "zeros"},
            "training": {"steps": 1000, "batch_size": 8, "seq_len": 128,
                         "lr": 3e-4, "alpha": 0.5, "temperature": 2.0},
            "stages": {
                "P1": {"seeds": STAGE_SEEDS["P1"],
                       "lora": {"rank": MAIN_LORA["rank"], "alpha": MAIN_LORA["alpha"]}},
                "P2": {"seeds": STAGE_SEEDS["P2"], "configs": list(P2_CONFIGS),
                       "diagnostic_only": True},
                "P3": {"seeds": STAGE_SEEDS["P3"],
                       "lora": {"rank": MAIN_LORA["rank"], "alpha": MAIN_LORA["alpha"]}},
                "P4": {"verification": "verify_domain_adaptation22.py"},
            },
        },
    }
    prov_path = results_dir / "domain_adapt22_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    payload["data_match"] = data_match
    payload["provenance"] = provenance
    payload["p1_diagnostic"] = {
        "result_file": p1_result.name,
        "blocks_file": p1_blocks.name,
        "checkpoints_dir": "domain_adapt22_out/checkpoints_p1",
        "verdict": p1_payload.get("verdict"),
        "manipulation": p1_payload.get("manipulation"),
    }
    payload["p2_diagnostics"] = {
        "summary_file": p2_summary_path.name,
        "summary_sha256": sha256_file(p2_summary_path),
        "configs": [{"name": e["name"], "rank": e["rank"], "alpha": e["alpha"],
                     "scale": e["scale"], "passed": e["passed"],
                     "verdict": e["verdict"]} for e in p2_summary["configs"]],
        "does_not_participate_in_main_verdict": True,
    }
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")

    # ---------------- P4: recomputation / package verification ----------------
    verify_cmd = [
        sys.executable, str(step29 / "verify_domain_adaptation22.py"),
        "--result", str(result_path),
        "--blocks", str(blocks_path),
        "--baseline-blocks", str(baseline_blocks),
        "--provenance", str(prov_path),
        "--check-fingerprints",
    ]
    print("[P4 verify]", " ".join(verify_cmd), flush=True)
    vproc = subprocess.run(verify_cmd, cwd=str(step29), capture_output=True,
                           text=True, check=False)
    verify_json_path = results_dir / "domain_adapt22_p4_verification.json"
    try:
        verify_payload = json.loads(vproc.stdout)
    except Exception:
        verify_payload = {"ok": False, "stdout": vproc.stdout,
                          "stderr": vproc.stderr, "returncode": vproc.returncode}
    verify_payload["returncode"] = vproc.returncode
    verify_json_path.write_text(json.dumps(verify_payload, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
    payload["p4_verification"] = {
        "file": verify_json_path.name,
        "sha256": sha256_file(verify_json_path),
        "ok": bool(verify_payload.get("ok")),
        "returncode": vproc.returncode,
    }
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")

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
        "p4_verification_ok": bool(verify_payload.get("ok")),
        "blocks_file": "domain_adapt22_blocks.npz",
        "blocks_sha256": blocks_sha,
        "result_file": result_path.name,
        "result_sha256": sha256_file(result_path),
        "provenance_file": prov_path.name,
        "provenance_sha256": sha256_file(prov_path),
        "checkpoints_dir": "domain_adapt22_out/checkpoints",
        "checkpoints": checkpoint_hashes,
        "p1_checkpoints": p1_artifacts["checkpoints"],
        "p2_checkpoints": {name: art["checkpoints"]
                           for name, art in p2_artifacts.items()},
        "p2_summary_file": p2_summary_path.name,
        "p2_summary_sha256": sha256_file(p2_summary_path),
        "p4_verification_file": verify_json_path.name,
        "p4_verification_sha256": sha256_file(verify_json_path),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_path = results_dir / "domain_adapt22_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print("[result]", json.dumps({
        "verdict": payload.get("verdict"),
        "p4_verification_ok": bool(verify_payload.get("ok")),
        "manipulation": payload.get("manipulation"),
        "benefit": (payload.get("benefit") or {}).get("delta"),
        "retention": (payload.get("retention") or {}).get("delta"),
        "interference": ((payload.get("interference") or {}).get("general") or {}),
        "p2_diagnostics": payload.get("p2_diagnostics"),
        "seconds": payload.get("seconds"),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
