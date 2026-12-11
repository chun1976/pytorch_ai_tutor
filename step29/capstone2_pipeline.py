#!/usr/bin/env python3
"""Step 29 pipeline: prepare → train → eval → report (resumable, dry-run)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from eval_suite import evaluate  # noqa: E402
from skill_gate import build as build_skills  # noqa: E402
from task_set import build_tasks  # noqa: E402


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def stage_prepare(cfg: dict, out: Path) -> dict:
    from memory_store import MemoryStore

    memory_root = out / "memory"
    memory = MemoryStore(memory_root)
    for task in build_tasks():
        if "fact" in task:
            memory.write(scope="user", kind="fact", content=task["fact"],
                         reason="step29 seed", ttl_days=365, confidence=0.9)
    skills, gate = build_skills(out / "skills")
    return {"memory_items": len(memory.search("memory-project", limit=50)),
            "skills_gate": gate}


def stage_train(cfg: dict, out: Path, skip: bool) -> dict:
    train = cfg.get("train", {})
    if skip:
        return {"skipped": True, "reason": "--skip-train"}
    pretrained = ROOT / "step12" / "checkpoints" / "latest.pt"
    command = [sys.executable, str(ROOT / "step12" / "sft_from_base.py"),
               "--pretrained", str(pretrained),
               "--data", str(ROOT / "step11" / "data" / "alpaca_style.jsonl"),
               "--tokenizer", str(ROOT / "step12" / "data" / "tokenizer.json"),
               "--max-steps", str(train.get("steps", 20)),
               "--batch-size", str(train.get("batch_size", 4)),
               "--max-seq-len", str(train.get("seq_len", 128)),
               "--device", str(cfg.get("device", "cpu")),
               "--out-dir", str(out / "train"),
               "--checkpoint-dir", str(out / "train" / "ckpt")]
    started = time.perf_counter()
    proc = subprocess.run(command, cwd=str(ROOT / "step12"), capture_output=True, text=True)
    return {"steps": train.get("steps", 20), "exit": proc.returncode,
            "seconds": round(time.perf_counter() - started, 1),
            "stderr_tail": proc.stderr[-300:] if proc.returncode else ""}


def stage_eval(cfg: dict, out: Path) -> dict:
    from memory_store import MemoryStore
    from registry import Registry

    memory = MemoryStore(out / "memory")
    skills = Registry(out / "skills")
    tasks = build_tasks()
    return evaluate(tasks, memory, skills)


def stage_report(cfg: dict, out: Path, payload: dict) -> dict:
    from capstone2_report import write_report

    gate = json.loads((out / "state.json").read_text())["stages"].get("prepare", {}).get("skills_gate", {})
    return write_report(out, payload, gate=gate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 29 capstone II")
    parser.add_argument("--config", default=str(HERE / "configs" / "tiny.yaml"))
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--only", choices=["prepare", "train", "eval", "report"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"stages": {}}

    def run(name, fn):
        if args.only and args.only != name:
            return
        if name in state["stages"] and not args.force and not args.only:
            print(f"[skip] {name}")
            return
        print(f"[stage] {name}")
        if args.dry_run:
            print(f"[dry] {name} (nothing written)")
            return
        started = time.perf_counter()
        record = fn()
        record.update({"seconds": round(time.perf_counter() - started, 1),
                       "finished_at": utcnow()})
        state["stages"][name] = record
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
        print(f"[done] {name} in {record['seconds']}s")

    run("prepare", lambda: stage_prepare(cfg, out))
    run("train", lambda: stage_train(cfg, out, args.skip_train))
    run("eval", lambda: stage_eval(cfg, out))
    run("report", lambda: stage_report(cfg, out, state["stages"].get("eval", {})))
    if not args.dry_run:
        print(f"[results] {out}")


if __name__ == "__main__":
    main()
