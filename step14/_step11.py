"""Load step11 modules by file path without colliding with step12/model.py.

Reuses the same importlib-by-path pattern from step13/_step11.py so that
step14 can independently load the DecoderOnlyLM + SimpleTokenizer without
triggering a collision when pytest collects step12 and step14 together.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_STEP11_DIR = Path(__file__).parent.parent / "step11"


def _load(module_name: str, filename: str):
    path = _STEP11_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_model = _load("step14_shared_model", "model.py")

# sft_lora.py 内部使用 `from model import ...`，临时指向 step11 版本
_previous_model = sys.modules.get("model")
sys.modules["model"] = _model
try:
    _sft = _load("step14_shared_sft_lora", "sft_lora.py")
finally:
    if _previous_model is None:
        sys.modules.pop("model", None)
    else:
        sys.modules["model"] = _previous_model

DecoderOnlyLM = _model.DecoderOnlyLM
DecoderOnlyLMConfig = _model.DecoderOnlyLMConfig
LoRALinear = _model.LoRALinear

SimpleTokenizer = _sft.SimpleTokenizer
InstructionSample = _sft.InstructionSample
InstructionDataset = _sft.InstructionDataset
TrainConfig = _sft.TrainConfig
