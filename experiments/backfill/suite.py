#!/usr/bin/env python3
"""Backfill suite: re-run the chapters that were only ever validated on CPU.

One Kaggle session, many experiments, sequential, resumable. Kaggle queue time is
the scarce resource here, so everything shares a single GPU allocation instead of
one kernel per experiment.

    python suite.py --list
    python suite.py --dry-run
    python suite.py --device cuda --out /kaggle/working/backfill
    python suite.py --only rope,clip --force

Design rules:
  - a failing experiment never aborts the suite; it is recorded as failed;
  - every experiment declares the files it must produce, checked afterwards;
  - rerunning skips anything already complete (``--force`` redoes it).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _p(*parts: str) -> str:
    return str(ROOT.joinpath(*parts))


def base_ckpt(out: Path) -> Path:
    return out / "ckpt"


def specs(out: Path, device: str) -> list[dict]:
    """Ordered experiment definitions. Later specs may use earlier artifacts."""
    ck = base_ckpt(out)
    sft = ck / "sft" / "sft.pt"
    pre = ck / "pretrain" / "latest.pt"
    prefs = _p("step13", "data", "preferences.jsonl")   # step13/14 read this path by default
    tok = _p("step12", "data", "tokenizer.json")

    return [
        dict(name="data", stage="base", cwd="step12", provides=["data/tokenizer.json"],
             commands=[
                 ["python", "prepare_corpus.py", "--source", "local", "--chars", "200000",
                  "--out-dir", "data"],
                 ["python", "tokenizer.py", "--corpus", "data/train.txt", "--vocab-size",
                  "1024", "--mode", "char", "--out", "data/tokenizer.json"],
             ], check=["step12/data/tokenizer.json"]),

        dict(name="pretrain_small", stage="base", cwd="step12", timeout=3600,
             commands=[["python", "train_pretrain.py", "--preset", "small",
                        "--max-steps", "1200", "--batch-size", "16", "--grad-accum", "2",
                        "--seq-len", "512", "--device", device, "--seed", "42",
                        "--checkpoint-dir", str(ck / "pretrain"),
                        "--results-dir", str(out / "pretrain"),
                        "--val-every", "300", "--sample-every", "600"]],
             check=[str(pre), str(out / "pretrain" / "pretrain.json")]),

        dict(name="sft", stage="base", cwd="step12", timeout=1800, needs="pretrain_small",
             commands=[["python", "sft_from_base.py", "--pretrained", str(pre),
                        "--data", _p("step11", "data", "alpaca_style.jsonl"),
                        "--tokenizer", tok, "--max-steps", "300", "--batch-size", "8",
                        "--max-seq-len", "512", "--device", device, "--seed", "42",
                        "--out-dir", str(out / "sft"),
                        "--checkpoint-dir", str(ck / "sft")]],
             check=[str(sft)]),

        dict(name="prefs", stage="align", cwd="step13", needs="sft",
             commands=[["python", "make_preference_data.py"]],
             check=[str(prefs)]),

        dict(name="rm", stage="align", cwd="step13", timeout=1800, needs="prefs",
             # step13 trains its own DecoderOnlyLM; a step12 GPT checkpoint is incompatible
             commands=[["python", "train_rm.py", "--data", str(prefs),
                        "--epochs", "2", "--device", device,
                        "--checkpoint-dir", str(ck / "rm")]],
             check=[_p("step13", "results", "rm.json")]),

        dict(name="dpo", stage="align", cwd="step13", timeout=1800, needs="prefs",
             commands=[["python", "dpo_train.py", "--data", str(prefs),
                        "--max-steps", "150",
                        "--device", device, "--out", str(out / "dpo")]],
             check=[str(out / "dpo" / "results" / "dpo.json")]),

        dict(name="ppo", stage="rl", cwd="step14", timeout=1800, needs="sft",
             commands=[["python", "ppo_train.py", "--steps", "40", "--device", device,
                        "--out", str(out / "ppo"), "--checkpoint-dir", str(ck / "ppo")]],
             check=[str(out / "ppo" / "results" / "ppo.json")]),

        dict(name="grpo", stage="rl", cwd="step14", timeout=1800, needs="sft",
             commands=[["python", "grpo_train.py", "--steps", "40", "--device", device,
                        "--out", str(out / "grpo"), "--checkpoint-dir", str(ck / "grpo")]],
             check=[str(out / "grpo" / "results" / "grpo.json")]),

        dict(name="ptq", stage="compress", cwd="step23", timeout=1200, needs="sft",
             commands=[["python", "quant_gpt.py", "--checkpoint", str(sft),
                        "--device", device, "--eval-samples", "64", "--seq-len", "512",
                        "--out", str(out / "ptq.json")]],
             check=[str(out / "ptq.json")]),

        dict(name="rope", stage="context", cwd="step19", timeout=1200, needs="pretrain_small",
             commands=[["python", "compare_rope.py", "--checkpoint", str(pre),
                        "--trained-len", "512", "--target-len", "4096",
                        "--out", str(out / "rope.json")]],
             check=[str(out / "rope.json")]),

        dict(name="parity", stage="parity", cwd=".", timeout=600,
             commands=[[sys.executable, "experiments/parity.py",
                        "--out", str(out / "parity.json")]],
             check=[str(out / "parity.json")]),

        dict(name="ddp", stage="scale", cwd="step07", timeout=1800,
             # Kaggle 容器里 c10d 的 store 会落到 localhost:<random> 且连不上：
             # 用静态 rendezvous + 强制 IPv4 + 关闭 libuv
             env={"USE_LIBUV": "0", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29501"},
             commands=[[sys.executable, "-m", "torch.distributed.run",
                        "--nnodes=1", "--nproc_per_node=2",
                        "--master_addr=127.0.0.1", "--master_port=29501",
                        "train_ddp.py", "--epochs", "2", "--batch-size", "64"]],
             check=[]),

        dict(name="clip", stage="multimodal", cwd="step20", timeout=1800,
             commands=[["python", "train_clip.py", "--device", device, "--steps", "300",
                        "--save", str(out / "clip.pt"),
                        "--out", str(out / "clip.json")]],
             check=[str(out / "clip.pt"), str(out / "clip.json")]),

        dict(name="caption", stage="multimodal", cwd="step20", timeout=1800, needs="clip",
             commands=[["python", "train_caption.py", "--device", device, "--steps", "200",
                        "--clip", str(out / "clip.pt"), "--out", str(out / "caption.json")]],
             check=[str(out / "caption.json")]),
    ]


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"done": [], "results": {}}


def save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def execute(spec: dict, out: Path, force: bool, dry_run: bool) -> dict:
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = {"name": spec["name"], "stage": spec.get("stage"), "commands": []}

    for command in spec["commands"]:
        printable = " ".join(command)
        print(f"  $ (cd {spec['cwd']} && {printable})")
        if dry_run:
            record["commands"].append({"command": printable, "dry_run": True})
            continue
        log_path = logs / f"{spec['name']}.log"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n$ {printable}\n")
            handle.flush()
            proc = subprocess.run(command, cwd=_p(spec["cwd"]), stdout=handle,
                                  stderr=subprocess.STDOUT,
                                  env={**os.environ, **spec.get("env", {})})
        record["commands"].append({"command": printable, "exit": proc.returncode})
        if proc.returncode != 0:
            record["exit"] = proc.returncode
            break

    record.setdefault("exit", 0)
    record["seconds"] = round(time.perf_counter() - started, 1)
    missing = [path for path in spec.get("check", []) if not Path(path).exists()]
    record["missing"] = missing
    record["ok"] = record["exit"] == 0 and not missing
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU backfill suite")
    parser.add_argument("--out", default="backfill_out")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only", default=None, help="comma separated spec names")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    out = Path(args.out).expanduser()
    if not out.is_absolute():
        out = ROOT / "experiments" / "backfill" / out
    definitions = specs(out, args.device)
    names = [spec["name"] for spec in definitions]
    if args.list:
        for spec in definitions:
            print(f"{spec['name']:14s} {spec.get('stage',''):12s} {spec['cwd']}")
        return 0

    selected = definitions
    if args.only:
        wanted = {part.strip() for part in args.only.split(",")}
        unknown = wanted - set(names)
        if unknown:
            print(f"[fail] unknown specs: {sorted(unknown)}")
            return 2
        selected = [spec for spec in definitions if spec["name"] in wanted]

    if args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    else:
        out.mkdir(parents=True, exist_ok=True)

    state_path = out / "suite_state.json"
    state = load_state(state_path)
    for spec in selected:
        if not args.force and spec["name"] in state["done"]:
            print(f"[skip] {spec['name']} (done; --force to redo)")
            continue
        print(f"[run] {spec['name']}")
        record = execute(spec, out, args.force, args.dry_run)
        if args.dry_run:
            print(f"[dry] {spec['name']}")
            continue
        state["results"][spec["name"]] = record
        if record["ok"]:
            state["done"] = sorted(set(state["done"] + [spec["name"]]))
        save_state(state_path, state)
        status = "ok" if record["ok"] else f"FAILED exit={record['exit']} missing={record['missing']}"
        print(f"[{status}] {spec['name']} in {record['seconds']}s")

    if not args.dry_run:
        summary = {name: state["results"].get(name, {}).get("ok")
                   for name in names if name in state["results"]}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[summary] {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
