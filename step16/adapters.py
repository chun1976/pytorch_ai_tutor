#!/usr/bin/env python3
"""Step 16 — Adapters: unify eval against step11/12 checkpoints and historical results."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP11_DIR = _PROJECT_ROOT / "step11"
_STEP12_DIR = _PROJECT_ROOT / "step12"


# ---------------------------------------------------------------------------
# 1. EvalRecord
# ---------------------------------------------------------------------------

@dataclass
class EvalRecord:
    """Immutable-ish record of one evaluation run."""

    step: int
    artifact: str                        # e.g. "step11/checkpoints/latest.pt"
    source: str                          # "measured" | "historical"
    device: str
    tokenizer: str                       # tokenizer name / path used
    dataset: str                         # dataset identifier
    metrics: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    timestamp: str = ""                  # ISO-ish; filled by build_record
    dataset_hash: str = ""               # filled by build_record

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "artifact": self.artifact,
            "source": self.source,
            "device": self.device,
            "tokenizer": self.tokenizer,
            "dataset": self.dataset,
            "metrics": self.metrics,
            "warnings": self.warnings,
            "config": self.config,
            "timestamp": self.timestamp,
            "dataset_hash": self.dataset_hash,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 2. ModelAdapter protocol
# ---------------------------------------------------------------------------

class ModelAdapter(Protocol):
    """Interface that all model adapters must implement."""

    name: str
    tokenizer_name: str

    def eval_ppl(
        self,
        samples,
        max_seq_len: int = 128,
    ) -> dict:
        """Return {nll, tokens, chars, ppl, bpc}."""
        ...

    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 40,
    ) -> list[str]:
        """Greedy text generation for each prompt."""
        ...


# ---------------------------------------------------------------------------
# 3. Step 11 adapter
# ---------------------------------------------------------------------------

def _import_step11_modules():
    """Import step11 model and sft_lora by file path to avoid sys.path collisions."""
    import importlib.util
    import sys
    from pathlib import Path

    s11 = Path(__file__).parent.parent / "step11"

    def _load(module_name: str, filename: str):
        path = s11 / filename
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载 {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod

    model_mod = _load("step16_step11_model", "model.py")

    # sft_lora.py uses `from model import ...`; temporarily install it
    _prev_model = sys.modules.get("model")
    sys.modules["model"] = model_mod
    try:
        sft_mod = _load("step16_step11_sft", "sft_lora.py")
    finally:
        if _prev_model is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = _prev_model
    return model_mod, sft_mod


class Step11Adapter:
    """Evaluate a step11 DecoderOnlyLM checkpoint on PPL samples."""

    name = "step11"
    tokenizer_name = "SimpleTokenizer"

    def __init__(self, checkpoint: Path, data_path: Path, device: str = "cpu"):
        self.checkpoint = Path(checkpoint)
        self.data_path = Path(data_path)
        self.device = device
        self._model = None
        self._tokenizer = None
        self._max_seq_len = 256
        self._warns: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self.checkpoint.exists():
            self._warns.append(f"checkpoint missing: {self.checkpoint}")
            return
        model_mod, sft_mod = _import_step11_modules()
        DecoderOnlyLM = model_mod.DecoderOnlyLM
        DecoderOnlyLMConfig = model_mod.DecoderOnlyLMConfig
        SimpleTokenizer = sft_mod.SimpleTokenizer

        ckpt = torch_load(self.checkpoint)
        sd = ckpt.get("model_state_dict", {})
        cfg_dict = ckpt.get("config", {})
        model_cfg_dict = ckpt.get("model_config", {})

        # Rebuild SimpleTokenizer exactly like step11/evaluate.build_tokenizer
        tokenizer = SimpleTokenizer()
        texts: list[str] = []
        import json as _json
        with open(self.data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = _json.loads(line)
                except _json.JSONDecodeError:
                    continue
                inst = data.get("instruction", "")
                inp = data.get("input", "")
                out = data.get("output", "")
                # reproduce InstructionSample.full_text
                prompt_text = f"{inst}\n\n输入：{inp}\n\n输出：" if inp else f"{inst}\n\n输出："
                texts.append(f"{prompt_text}{out}")
        tokenizer.train_char_level(texts)
        self._tokenizer = tokenizer

        # Infer max_seq_len
        max_seq_len = self._infer_max_seq_len(sd)
        self._max_seq_len = max_seq_len

        cfg = DecoderOnlyLMConfig(
            d_model=model_cfg_dict.get("d_model", cfg_dict.get("d_model", 256)),
            n_heads=model_cfg_dict.get("n_heads", cfg_dict.get("n_heads", 8)),
            n_layers=model_cfg_dict.get("n_layers", cfg_dict.get("n_layers", 4)),
            vocab_size=model_cfg_dict.get("vocab_size", cfg_dict.get("vocab_size", 1024)),
            max_seq_len=max_seq_len,
            lora_rank=model_cfg_dict.get("lora_rank", cfg_dict.get("lora_rank", 4)),
            lora_alpha=model_cfg_dict.get("lora_alpha", cfg_dict.get("lora_alpha", 8.0)),
            lora_dropout=0.0,
            dropout=0.0,
            apply_lora=model_cfg_dict.get("apply_lora", cfg_dict.get("apply_lora", True)),
        )
        import torch
        self._model = DecoderOnlyLM(cfg).to(self.device)
        self._model.load_state_dict(sd)
        self._model.freeze_non_lora()
        self._model.eval()

    @staticmethod
    def _infer_max_seq_len(state_dict: dict) -> int:
        for key, value in state_dict.items():
            if key.endswith("rope_cos"):
                return int(value.shape[2])
        return 256

    def eval_ppl(self, samples, max_seq_len: int | None = None) -> dict:
        """Evaluate PPL. Returns {nll, tokens, chars, ppl, bpc}."""
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader

        if self._model is None:
            return {"nll": float("nan"), "tokens": 0, "chars": 0,
                    "ppl": float("nan"), "bpc": float("nan")}

        seq_len = max_seq_len or self._max_seq_len
        total_nll = 0.0
        total_tokens = 0
        total_chars = 0

        # Build mini-dataset from samples
        class _PplDataset:
            def __init__(self, samples, tokenizer, max_seq_len):
                self.samples = samples
                self.tok = tokenizer
                self.max_seq = max_seq_len

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, idx):
                s = self.samples[idx]
                prompt_ids = self.tok.encode(s.prompt)
                full_ids = self.tok.encode(f"{s.prompt}{s.reference}")
                prompt_len = min(len(prompt_ids), max(len(full_ids) - 1, 0))
                if len(full_ids) > self.max_seq:
                    full_ids = full_ids[:self.max_seq]
                pad_id = self.tok.vocab.get("<pad>", 0)
                if len(full_ids) < self.max_seq:
                    full_ids += [pad_id] * (self.max_seq - len(full_ids))
                return (
                    torch.tensor(full_ids, dtype=torch.long),
                    torch.tensor(prompt_len, dtype=torch.long),
                    torch.tensor(len(s.reference), dtype=torch.long),
                )

        ds = _PplDataset(samples, self._tokenizer, seq_len)
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        pad_id = self._tokenizer.vocab.get("<pad>", 0)

        with torch.no_grad():
            for batch_ids, prompt_lens, ref_chars in loader:
                input_ids = batch_ids.to(self.device)
                labels = input_ids.clone()
                for b in range(input_ids.size(0)):
                    pl = int(prompt_lens[b].item())
                    labels[b, :pl] = -100
                labels[input_ids == pad_id] = -100
                logits = self._model(input_ids)["logits"]
                logits_shifted = logits[:, :-1, :].reshape(-1, logits.size(-1))
                labels_shifted = labels[:, 1:].reshape(-1)
                loss = F.cross_entropy(logits_shifted, labels_shifted,
                                       ignore_index=-100, reduction="sum")
                total_nll += loss.item()
                valid = labels_shifted != -100
                total_tokens += int(valid.sum().item())
                total_chars += int(ref_chars.sum().item())

        import math as _math
        avg_nll = total_nll / max(total_tokens, 1)
        ppl = _math.exp(avg_nll) if avg_nll <= 50 else float("inf")
        bpc = avg_nll * total_tokens / _math.log(2) / max(total_chars, 1) if total_chars > 0 else float("nan")
        return {
            "nll": avg_nll,
            "tokens": total_tokens,
            "chars": total_chars,
            "ppl": ppl,
            "bpc": bpc,
        }

    def generate(self, prompts: list[str], max_new_tokens: int = 40) -> list[str]:
        import torch
        if self._model is None:
            return []
        outputs = []
        with torch.no_grad():
            for prompt in prompts:
                ids = self._tokenizer.encode(prompt)
                if not ids:
                    continue
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                gen = self._model.generate(input_ids, max_new_tokens=max_new_tokens,
                                           temperature=0.0)
                gen_ids = gen[0].tolist()
                outputs.append(self._tokenizer.decode(gen_ids[len(ids):]))
        return outputs

    @property
    def warnings(self) -> list[str]:
        return list(self._warns)


# ---------------------------------------------------------------------------
# 4. Step 12 adapter
# ---------------------------------------------------------------------------

def _import_step12_modules():
    """Import step12/model.py and step12/tokenizer.py by file path."""
    import importlib.util
    import sys
    from pathlib import Path

    s12 = Path(__file__).parent.parent / "step12"

    def _load(module_name: str, filename: str):
        path = s12 / filename
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载 {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod

    model_mod = _load("step16_step12_model", "model.py")
    tok_mod = _load("step16_step12_tokenizer", "tokenizer.py")
    return model_mod, tok_mod


class Step12Adapter:
    """Evaluate a step12 GPT checkpoint on PPL samples."""

    name = "step12"
    tokenizer_name = "BPETokenizer"

    def __init__(self, checkpoint: Path, tokenizer_path: Path, device: str = "cpu"):
        self.checkpoint = Path(checkpoint)
        self.tokenizer_path = Path(tokenizer_path)
        self.device = device
        self._model = None
        self._tokenizer = None
        self._max_seq_len = 512
        self._warns: list[str] = []
        self._load()

    def _load(self) -> None:
        import torch
        if not self.checkpoint.exists():
            self._warns.append(f"checkpoint missing: {self.checkpoint}")
            return
        if not self.tokenizer_path.exists():
            self._warns.append(f"tokenizer missing: {self.tokenizer_path}")
            return

        model_mod, tok_mod = _import_step12_modules()
        GPT = model_mod.GPT
        GPTConfig = model_mod.GPTConfig
        BPETokenizer = tok_mod.BPETokenizer

        ckpt = torch_load(self.checkpoint)
        sd = ckpt.get("model_state_dict", {})
        cfg_dict = ckpt.get("config", {})

        # GPTConfig from checkpoint config
        cfg = GPTConfig(
            d_model=cfg_dict.get("d_model", 256),
            n_heads=cfg_dict.get("n_heads", 8),
            n_layers=cfg_dict.get("n_layers", 4),
            vocab_size=cfg_dict.get("vocab_size", 4096),
            max_seq_len=cfg_dict.get("max_seq_len", 512),
            n_kv_heads=cfg_dict.get("n_kv_heads"),
            ffn_hidden=cfg_dict.get("ffn_hidden"),
            dropout=cfg_dict.get("dropout", 0.0),
            tie_weights=cfg_dict.get("tie_weights", True),
            norm_type=cfg_dict.get("norm_type", "rmsnorm"),
        )
        self._max_seq_len = cfg.max_seq_len
        model = GPT(cfg).to(self.device)
        model.load_state_dict(sd)
        model.eval()
        self._model = model

        self._tokenizer = BPETokenizer.load(self.tokenizer_path)

    def eval_ppl(self, samples, max_seq_len: int | None = None) -> dict:
        """Evaluate PPL. ignore_index=-100 for GPT."""
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader
        import math as _math

        if self._model is None or self._tokenizer is None:
            return {"nll": float("nan"), "tokens": 0, "chars": 0,
                    "ppl": float("nan"), "bpc": float("nan")}

        seq_len = max_seq_len or self._max_seq_len
        total_nll = 0.0
        total_tokens = 0
        total_chars = 0

        class _PplDataset:
            def __init__(self, samples, tokenizer, max_seq_len):
                self.samples = samples
                self.tok = tokenizer
                self.max_seq = max_seq_len

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, idx):
                s = self.samples[idx]
                prompt_ids = self.tok.encode(s.prompt)
                full_ids = self.tok.encode(f"{s.prompt}{s.reference}")
                prompt_len = min(len(prompt_ids), max(len(full_ids) - 1, 0))
                if len(full_ids) > self.max_seq:
                    full_ids = full_ids[:self.max_seq]
                pad_id = self.tok._vocab.get("<pad>", 0)
                if len(full_ids) < self.max_seq:
                    full_ids += [pad_id] * (self.max_seq - len(full_ids))
                return (
                    torch.tensor(full_ids, dtype=torch.long),
                    torch.tensor(prompt_len, dtype=torch.long),
                    torch.tensor(len(s.reference), dtype=torch.long),
                )

        ds = _PplDataset(samples, self._tokenizer, seq_len)
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        pad_id = self._tokenizer._vocab.get("<pad>", 0)

        with torch.no_grad():
            for batch_ids, prompt_lens, ref_chars in loader:
                input_ids = batch_ids.to(self.device)
                labels = input_ids.clone()
                for b in range(input_ids.size(0)):
                    pl = int(prompt_lens[b].item())
                    labels[b, :pl] = -100
                labels[input_ids == pad_id] = -100
                logits = self._model(input_ids, labels=None)["logits"]
                logits_shifted = logits[:, :-1, :].reshape(-1, logits.size(-1))
                labels_shifted = labels[:, 1:].reshape(-1)
                loss = F.cross_entropy(logits_shifted, labels_shifted,
                                       ignore_index=-100, reduction="sum")
                total_nll += loss.item()
                valid = labels_shifted != -100
                total_tokens += int(valid.sum().item())
                total_chars += int(ref_chars.sum().item())

        avg_nll = total_nll / max(total_tokens, 1)
        ppl = _math.exp(avg_nll) if avg_nll <= 50 else float("inf")
        bpc = avg_nll * total_tokens / _math.log(2) / max(total_chars, 1) if total_chars > 0 else float("nan")
        return {
            "nll": avg_nll,
            "tokens": total_tokens,
            "chars": total_chars,
            "ppl": ppl,
            "bpc": bpc,
        }

    def generate(self, prompts: list[str], max_new_tokens: int = 40) -> list[str]:
        import torch
        if self._model is None or self._tokenizer is None:
            return []
        outputs = []
        with torch.no_grad():
            for prompt in prompts:
                ids = self._tokenizer.encode(prompt)
                if not ids:
                    continue
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                gen = self._model.generate(input_ids, max_new_tokens=max_new_tokens,
                                           temperature=0.0)
                gen_ids = gen[0].tolist()
                outputs.append(self._tokenizer.decode(gen_ids[len(ids):]))
        return outputs

    @property
    def warnings(self) -> list[str]:
        return list(self._warns)


# ---------------------------------------------------------------------------
# 5. Historical result loader
# ---------------------------------------------------------------------------

def torch_load(path: Path):
    """Thin wrapper around torch.load that works with weights_only default."""
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def load_historical(step: int, root: Path | str = "") -> EvalRecord:
    """Load pre-built results JSONs from a step directory.

    Returns an EvalRecord with source="historical".  Missing keys are tolerated;
    absent files yield empty metrics.
    """
    r = Path(root)
    if not r.is_absolute():
        r = _PROJECT_ROOT / r

    warnings: list[str] = []
    metrics: dict = {}
    artifact = ""

    if step == 12:
        p = r / "step12" / "results" / "pretrain.json"
        artifact = str(p)
        if p.exists():
            with open(p) as f:
                data = json.load(f)
            bvl = data.get("best_val_loss")
            metrics["best_val_loss"] = bvl
            if bvl is not None:
                import math as _math
                metrics["ppl"] = _math.exp(min(float(bvl), 50.0))
            metrics["total_steps"] = data.get("total_steps")
            total_steps = data.get("total_steps")
            if total_steps is not None and total_steps <= 30:
                warnings.append(
                    "30-step CPU baseline; docs 200-step not in JSON"
                )
        else:
            warnings.append(f"pretrain.json not found at {p}")

    elif step == 13:
        for fname in ["rm", "dpo", "winrate"]:
            p = r / "step13" / "results" / f"{fname}.json"
            if p.exists():
                with open(p) as f:
                    data = json.load(f)
                if fname == "rm":
                    metrics["rm_best_accuracy"] = data.get("best_accuracy")
                elif fname == "dpo":
                    epochs = data.get("epoch_metrics") or []
                    if epochs:
                        last = epochs[-1]
                        metrics["dpo_final_loss"] = last.get("loss")
                        metrics["dpo_final_margin"] = last.get("margin")
                    else:
                        metrics["dpo_final_loss"] = data.get("final_loss")
                        metrics["dpo_final_margin"] = data.get("final_margin")
                elif fname == "winrate":
                    metrics["winrate_policy"] = data.get("policy_win_rate")
                    metrics["winrate_baseline"] = data.get("baseline_win_rate")
            else:
                warnings.append(f"{fname}.json not found")

    elif step == 14:
        p_ppo = r / "step14" / "results" / "ppo.json"
        p_grpo = r / "step14" / "results" / "grpo.json"
        ckpt_ppo = r / "step14" / "checkpoints" / "ppo.pt"
        for label, p in [("ppo", p_ppo), ("grpo", p_grpo)]:
            if p.exists():
                with open(p) as f:
                    data = json.load(f)
                log = data.get("log_data", [])
                if log:
                    last = log[-1]
                    metrics[f"{label}_final_mean_reward"] = last.get("mean_reward")
                    metrics[f"{label}_final_approx_kl"] = last.get("approx_kl")
                    metrics[f"{label}_final_entropy"] = last.get("entropy")
            else:
                warnings.append(f"{label}.json not found")
        if ckpt_ppo.exists():
            warnings.append(
                "step14/checkpoints/ppo.pt exists; caller may choose measured over historical"
            )

    elif step == 15:
        p_bench = r / "step15" / "results" / "benchmark.json"
        if p_bench.exists():
            with open(p_bench) as f:
                data = json.load(f)
            keys = ["fp32", "ptq_int8", "gptq_lite", "qlora_nf4"]
            metrics["methods"] = {k: data.get(k, {}) for k in keys if k in data}
            fp32 = data.get("fp32", {})
            metrics["ppl"] = fp32.get("ppl")
            metrics["storage_mb"] = fp32.get("storage_mb")
            metrics["total_params"] = data.get("config", {}).get("total_params")
        else:
            # fallback individual JSONs
            for fname in ["ptq", "gptq", "qlora", "qat"]:
                p = r / "step15" / "results" / f"{fname}.json"
                if p.exists():
                    with open(p) as f:
                        metrics[fname] = json.load(f)
            warnings.append(
                "benchmark.json not found; loaded individual JSONs. "
                "gptq.json eval_samples may differ and method/note may be stale."
            )

    else:
        warnings.append(f"no historical loader for step {step}")

    return EvalRecord(
        step=step,
        artifact=artifact,
        source="historical",
        device="cpu",
        tokenizer="",
        dataset="historical",
        metrics=metrics,
        warnings=warnings,
        config={},
    )


# ---------------------------------------------------------------------------
# 6. Build-record helper
# ---------------------------------------------------------------------------

def build_record(
    step: int,
    artifact: str,
    source: str,
    device: str,
    tokenizer: str,
    dataset: str,
    metrics: dict,
    warnings: list[str] | None = None,
    config: dict | None = None,
    dataset_hash: str = "",
) -> EvalRecord:
    """Convenience constructor with auto-generated timestamp."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    return EvalRecord(
        step=step,
        artifact=artifact,
        source=source,
        device=device,
        tokenizer=tokenizer,
        dataset=dataset,
        metrics=metrics,
        warnings=warnings or [],
        config=config or {},
        timestamp=ts,
        dataset_hash=dataset_hash,
    )


# ---------------------------------------------------------------------------
# Adapter selection helper
# ---------------------------------------------------------------------------

def make_adapter(
    step: int,
    checkpoint: Path | None = None,
    data_path: Path | None = None,
    tokenizer_path: Path | None = None,
    device: str = "cpu",
) -> ModelAdapter | None:
    """Return a ModelAdapter for the given step, or None if checkpoint is missing.

    Step 11 and 12 have dedicated adapters.  Steps 13/14 use the same
    DecoderOnlyLM backbone as step 11, so they reuse Step11Adapter when the
    checkpoint has the standard ``model_state_dict / config`` schema.
    """
    if step == 11:
        if checkpoint is None or not checkpoint.exists():
            return None
        return Step11Adapter(checkpoint, data_path or (_STEP11_DIR / "data" / "alpaca_style.jsonl"), device)
    elif step == 12:
        if checkpoint is None or not checkpoint.exists():
            return None
        if tokenizer_path is None or not tokenizer_path.exists():
            return None
        return Step12Adapter(checkpoint, tokenizer_path, device)
    elif step in (13, 14):
        # Steps 13/14 policy checkpoints share the DecoderOnlyLM schema with step 11.
        # Fall back to step11's alpaca data for tokenizer training if not provided.
        if checkpoint is None or not checkpoint.exists():
            return None
        eff_data = data_path or (_STEP11_DIR / "data" / "alpaca_style.jsonl")
        return Step11Adapter(checkpoint, eff_data, device)
    else:
        return None
