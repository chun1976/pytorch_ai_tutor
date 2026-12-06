#!/usr/bin/env python3
"""Step 23: capstone pipeline — pretrain → SFT → quantize → evaluate → serve → extension.

Design rules (the point of the chapter):
  - every stage is a function with an explicit input/output asset;
  - a stage is skipped only when its output exists **and** state says it finished;
  - failures keep their logs and never delete earlier artifacts;
  - ``--dry-run`` prints the exact commands without running anything.

The tiny profile is a CPU smoke (~3-4 min). The cloud profile is the same code
with larger steps and ``device: cuda``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEP12 = ROOT / "step12"
STEP15 = ROOT / "step15"
STEP17 = ROOT / "step17"
STEP19 = ROOT / "step19"

STAGES = ("prepare", "pretrain", "sft", "quant", "eval", "serve", "extension")


class StageError(RuntimeError):
    pass


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def run_command(command: list[str], cwd: Path, dry_run: bool,
                log_dir: Path | None = None, tag: str | None = None) -> dict:
    printable = " ".join(str(part) for part in command)
    print(f"  $ (cd {cwd.name} && {printable})")
    if dry_run:
        return {"dry_run": True, "command": printable}
    cpu_before = _child_cpu_seconds()
    started = time.perf_counter()
    result = subprocess.run([str(part) for part in command], cwd=str(cwd),
                            capture_output=True, text=True)
    elapsed = round(time.perf_counter() - started, 1)
    cpu_used = round(_child_cpu_seconds() - cpu_before, 1)
    log_path = None
    if log_dir is not None and tag:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{tag}.log"
        log_path.write_text(
            f"$ {' '.join(str(part) for part in command)}\n"
            f"[exit] {result.returncode}  [wall] {elapsed}s  [cpu] {cpu_used}s\n\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}\n",
            encoding="utf-8")
    if result.returncode != 0:
        tail = (result.stderr or result.stdout)[-1200:]
        raise StageError(f"command failed ({result.returncode}): {printable}\n{tail}")
    return {"command": printable, "seconds": elapsed, "cpu_seconds": cpu_used,
            "log": str(log_path) if log_path else None,
            "stdout_tail": result.stdout[-400:]}


def _child_cpu_seconds() -> float:
    """CPU seconds burned by all reaped children (Linux/macOS)."""
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_utime + usage.ru_stime
    except Exception:                                  # noqa: BLE001
        return 0.0


def load_step12_module():
    import importlib.util

    if "step12_model" in sys.modules:
        return sys.modules["step12_model"]
    spec = importlib.util.spec_from_file_location("step12_model", STEP12 / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step12_model"] = module
    spec.loader.exec_module(module)
    return module


def load_tokenizer():
    import importlib.util

    if "step12_tokenizer" not in sys.modules:
        spec = importlib.util.spec_from_file_location("step12_tokenizer",
                                                      STEP12 / "tokenizer.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["step12_tokenizer"] = module
        spec.loader.exec_module(module)
    return sys.modules["step12_tokenizer"].BPETokenizer.load(STEP12 / "data" / "tokenizer.json")


def load_checkpoint(path: Path):
    import torch

    module = load_step12_module()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = module.GPTConfig(**checkpoint["config"])
    model = module.GPT(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, config, checkpoint


def packed_batches(text: str, tokenizer, seq_len: int, batch_size: int, batches: int,
                   seed: int = 0):
    import torch

    ids = tokenizer.encode(text)
    chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    generator = torch.Generator().manual_seed(seed)
    for _ in range(batches):
        index = torch.randint(0, len(chunks), (batch_size,), generator=generator)
        yield torch.tensor([chunks[i] for i in index.tolist()], dtype=torch.long)


def perplexity(model, text: str, tokenizer, seq_len: int, batch_size: int,
               batches: int, device: str = "cpu") -> float:
    import torch
    import torch.nn.functional as F

    model.eval().to(device)
    total, count = 0.0, 0
    with torch.no_grad():
        for input_ids in packed_batches(text, tokenizer, seq_len, batch_size, batches):
            input_ids = input_ids.to(device)
            logits = model(input_ids)["logits"]
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                   input_ids[:, 1:].reshape(-1))
            total += float(loss)
            count += 1
    return round(math.exp(total / max(1, count)), 4)


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def stage_prepare(ctx: dict) -> dict:
    assets = {
        "tokenizer": STEP12 / "data" / "tokenizer.json",
        "train": STEP12 / "data" / "train.txt",
        "val": STEP12 / "data" / "val.txt",
        "sft_data": ROOT / "step11" / "data" / "alpaca_style.jsonl",
    }
    missing = [name for name, path in assets.items() if not path.exists()]
    if missing:
        raise StageError(f"missing assets: {missing} (run step11/step12 data prep first)")
    fingerprints = {name: hashlib.sha1(path.read_bytes()).hexdigest()[:12]
                    for name, path in assets.items()}
    return {"assets": {name: str(path) for name, path in assets.items()},
            "fingerprints": fingerprints}


def stage_pretrain(ctx: dict) -> dict:
    cfg = ctx["config"]["pretrain"]
    out_dir = ctx["results"] / "pretrain"
    command = [ctx["python"], str(STEP12 / "train_pretrain.py"),
               "--preset", str(cfg["preset"]),
               "--max-steps", str(cfg["steps"]),
               "--batch-size", str(cfg["batch_size"]),
               "--grad-accum", str(cfg["grad_accum"]),
               "--seq-len", str(cfg["seq_len"]),
               "--device", str(ctx["config"]["device"]),
               "--seed", str(ctx["config"]["seed"]),
               "--checkpoint-dir", str(Path("..") / "step23" / "checkpoints" / "pretrain"),
               # honour the configured results dir, not a hardcoded step23/results
               "--results-dir", str(ctx["results"] / "pretrain"),
               "--val-every", str(max(1, cfg["steps"] // 2)),
               "--sample-every", str(max(1, cfg["steps"] // 2))]
    if ctx["config"].get("bf16"):
        command.append("--bf16")
    info = run_command(command, cwd=STEP12, dry_run=ctx["dry_run"],
                       log_dir=ctx.get("log_dir"), tag="stage_pretrain")
    checkpoint = ctx["checkpoints"] / "pretrain" / "latest.pt"
    result = {"command": info, "checkpoint": str(checkpoint),
              "exists": checkpoint.exists() or ctx["dry_run"]}
    if checkpoint.exists():
        _, _, payload = load_checkpoint(checkpoint)
        result["step"] = payload.get("step")
    return result


def stage_sft(ctx: dict) -> dict:
    cfg = ctx["config"]["sft"]
    pretrained = ctx["checkpoints"] / "pretrain" / "latest.pt"
    command = [ctx["python"], str(STEP12 / "sft_from_base.py"),
               "--pretrained", str(pretrained),
               "--data", str(ROOT / "step11" / "data" / "alpaca_style.jsonl"),
               "--tokenizer", str(STEP12 / "data" / "tokenizer.json"),
               "--max-steps", str(cfg["steps"]),
               "--batch-size", str(cfg["batch_size"]),
               "--max-seq-len", str(cfg["max_seq_len"]),
               "--device", str(ctx["config"]["device"]),
               "--seed", str(ctx["config"]["seed"]),
               "--checkpoint-dir", str(Path("..") / "step23" / "checkpoints" / "sft"),
               "--out-dir", str(ctx["results"] / "sft")]
    info = run_command(command, cwd=STEP12, dry_run=ctx["dry_run"],
                       log_dir=ctx.get("log_dir"), tag="stage_sft")
    checkpoint = ctx["checkpoints"] / "sft" / "sft.pt"
    result = {"command": info, "checkpoint": str(checkpoint),
              "exists": checkpoint.exists() or ctx["dry_run"]}
    if checkpoint.exists():
        _, _, payload = load_checkpoint(checkpoint)
        result["step"] = payload.get("step")
        result["val_loss"] = payload.get("val_loss")
    return result


def stage_quant(ctx: dict) -> dict:
    cfg = ctx["config"]["quant"]
    checkpoint = ctx["checkpoints"] / "sft" / "sft.pt"
    out_path = ctx["results"] / "ptq.json"
    # Step 15's CLI targets Step 13/14's DecoderOnlyLM; the capstone reuses its
    # quant_utils on the Step 12 GPT (see quant_gpt.py for why).
    command = [ctx["python"], str(HERE / "quant_gpt.py"),
               "--checkpoint", str(checkpoint),
               "--device", str(ctx["config"]["device"]),
               "--eval-samples", str(cfg["eval_samples"]),
               "--seq-len", str(cfg["seq_len"]),
               "--out", str(out_path)]
    info = run_command(command, cwd=HERE, dry_run=ctx["dry_run"],
                       log_dir=ctx.get("log_dir"), tag="stage_quant")
    result = {"command": info, "out": str(out_path)}
    if out_path.exists():
        result.update(json.loads(out_path.read_text(encoding="utf-8")))
    return result


def stage_eval(ctx: dict) -> dict:
    checkpoint = ctx["checkpoints"] / "sft" / "sft.pt"
    if ctx["dry_run"]:
        return {"dry_run": True, "checkpoint": str(checkpoint)}
    cfg = ctx["config"]["eval"]
    if not checkpoint.exists():
        raise StageError(f"missing SFT checkpoint: {checkpoint}")
    tokenizer = load_tokenizer()
    val_text = (STEP12 / "data" / "val.txt").read_text(encoding="utf-8", errors="ignore")
    model, _, _ = load_checkpoint(checkpoint)
    lm_ppl = perplexity(model, val_text, tokenizer, cfg["seq_len"], cfg["batch_size"],
                        cfg["batches"], device=ctx["config"]["device"])
    return {"checkpoint": str(checkpoint), "lm_ppl": lm_ppl,
            "metric": "plain LM PPL on step12 val (not completion-only)",
            "seq_len": cfg["seq_len"], "batches": cfg["batches"]}


def stage_serve(ctx: dict) -> dict:
    cfg = ctx["config"]["serve"]
    checkpoint = ctx["checkpoints"] / "sft" / "sft.pt"
    if ctx["dry_run"]:
        return {"dry_run": True, "checkpoint": str(checkpoint)}
    if not checkpoint.exists():
        raise StageError(f"missing SFT checkpoint: {checkpoint}")
    sys.path.insert(0, str(STEP17))
    from fastapi.testclient import TestClient
    from server import InferenceEngine, create_app

    model, config, _ = load_checkpoint(checkpoint)
    engine = InferenceEngine(model=model, tokenizer=load_tokenizer())
    engine.meta = {"source": str(checkpoint), "trained": True, "step": None}
    client = TestClient(create_app(engine))

    latencies, tokens = [], 0
    for _ in range(cfg["requests"]):
        started = time.perf_counter()
        response = client.post("/generate", json={"prompt": "人工智能的发展",
                                                  "max_new_tokens": cfg["max_new_tokens"],
                                                  "temperature": 0.0})
        latencies.append((time.perf_counter() - started) * 1000)
        response.raise_for_status()
        tokens += response.json()["new_tokens"]
    latencies.sort()
    return {"requests": cfg["requests"], "tokens": tokens,
            "latency_p50_ms": round(latencies[len(latencies) // 2], 2),
            "latency_p95_ms": round(latencies[min(len(latencies) - 1,
                                                   int(0.95 * len(latencies)))], 2),
            "vocab_size": config.vocab_size}


def stage_extension(ctx: dict) -> dict:
    checkpoint = ctx["checkpoints"] / "sft" / "sft.pt"
    if ctx["dry_run"]:
        return {"dry_run": True, "checkpoint": str(checkpoint)}
    cfg = ctx["config"]["extension"]
    if not checkpoint.exists():
        raise StageError(f"missing SFT checkpoint: {checkpoint}")
    if str(STEP19) not in sys.path:
        sys.path.insert(0, str(STEP19))
    from rope_ext import extend_rope

    tokenizer = load_tokenizer()
    val_text = (STEP12 / "data" / "val.txt").read_text(encoding="utf-8", errors="ignore")
    trained_len = ctx["config"]["sft"]["max_seq_len"]
    rows = []
    for seq_len in cfg["seq_lens"]:
        model, _, _ = load_checkpoint(checkpoint)
        entry = {"seq_len": seq_len, "factor": round(seq_len / trained_len, 2)}
        for method in cfg["methods"]:
            factor = seq_len / trained_len
            if factor <= 1.0 and method != "raw":
                entry[method] = entry.get("raw")   # tables are identical at 1x
                continue
            extend_rope(model, method, max(1.0, factor), seq_len,
                        trained_len=trained_len)
            entry[method] = perplexity(model, val_text, tokenizer, seq_len,
                                       1, 1, device=ctx["config"]["device"])
        rows.append(entry)
    return {"trained_len": trained_len, "rows": rows,
            "metric": "plain LM PPL by RoPE method"}


STAGE_FUNCS = {
    "prepare": stage_prepare,
    "pretrain": stage_pretrain,
    "sft": stage_sft,
    "quant": stage_quant,
    "eval": stage_eval,
    "serve": stage_serve,
    "extension": stage_extension,
}


# ---------------------------------------------------------------------------
# state + CLI
# ---------------------------------------------------------------------------
def select_stages(only: str | None = None, until: str | None = None) -> list[str]:
    stages = [only] if only else list(STAGES)
    if until:
        stages = stages[:stages.index(until) + 1]
    return stages


def should_skip(name: str, state: dict, results: Path, force: bool,
                config_changed: bool = False) -> bool:
    if force or config_changed:
        return False                      # config changed → artifacts are stale
    return name in state.get("completed", []) and (results / f"{name}.json").exists()


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"completed": [], "failed": None, "config_hash": None}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 23 capstone pipeline")
    parser.add_argument("--config", default=str(HERE / "configs" / "tiny.yaml"))
    parser.add_argument("--device", default=None, help="override config device")
    parser.add_argument("--until", default=None, choices=STAGES, help="stop after this stage")
    parser.add_argument("--only", default=None, choices=STAGES, help="run a single stage")
    parser.add_argument("--force", action="store_true", help="re-run completed stages")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.device:
        config["device"] = args.device

    # bf16 needs Ampere+ (T4/Turing has no bf16). Fall back with a warning instead
    # of letting autocast fail inside step12.
    if config.get("bf16") and str(config.get("device")).startswith("cuda"):
        try:
            import torch
            major, _minor = torch.cuda.get_device_capability(0)
            if major < 8:
                print(f"[warn] GPU compute capability {major}.x has no bf16; "
                      f"disabling bf16 (use fp32/fp16)")
                config["bf16"] = False
        except Exception as exc:                       # noqa: BLE001
            print(f"[warn] cannot query GPU capability ({exc}); disabling bf16")
            config["bf16"] = False

    checkpoints = HERE / config["paths"]["checkpoints"]
    results = HERE / config["paths"]["results"]
    checkpoints.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    config_hash = hashlib.sha1(Path(args.config).read_bytes()).hexdigest()[:12]
    state_path = results / "state.json"
    state = load_state(state_path)
    config_changed = state.get("config_hash") not in (None, config_hash)
    if config_changed:
        print(f"[warn] config changed ({state['config_hash']} → {config_hash}); "
              f"stale stages will be re-run (use --force to force everything)")
    state["config_hash"] = config_hash

    ctx = {"config": config, "checkpoints": checkpoints, "results": results,
           "python": sys.executable, "dry_run": args.dry_run,
           "log_dir": results / "logs"}

    stages = select_stages(args.only, args.until)

    print(f"[capstone] config={Path(args.config).name} device={config['device']} "
          f"stages={stages}")
    for name in stages:
        output = results / f"{name}.json"
        if should_skip(name, state, results, args.force, config_changed):
            print(f"[skip] {name} (already completed; --force to redo)")
            continue
        print(f"[stage] {name}")
        started = time.perf_counter()
        started_at = utcnow()
        try:
            payload = STAGE_FUNCS[name](ctx)
        except Exception as exc:  # noqa: BLE001
            state["failed"] = {"stage": name, "error": str(exc)[:800],
                               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            save_state(state_path, state)
            print(f"[fail] {name}: {exc}")
            raise SystemExit(1)
        payload.update({"stage": name, "seconds": round(time.perf_counter() - started, 1),
                        "started_at": started_at, "finished_at": utcnow(),
                        "device": config["device"], "platform": platform.platform(),
                        "python": platform.python_version(),
                        "config_hash": config_hash})
        if args.dry_run:
            print(f"[done] {name} (dry-run, nothing written)")
            continue
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        state["completed"] = sorted(set(state["completed"] + [name]))
        state["failed"] = None
        save_state(state_path, state)
        print(f"[done] {name} in {payload['seconds']}s → {output.name}")

    if not args.dry_run:
        from capstone_report import write_report
        report_path = write_report(HERE, results)
        print(f"[report] {report_path}")


if __name__ == "__main__":
    main()
