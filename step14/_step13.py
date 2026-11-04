"""Load step13 reward_model by path.

Used by step14 to optionally import RewardModel for the RMReward wrapper.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_STEP13_DIR = Path(__file__).parent.parent / "step13"


def _load(module_name: str, filename: str):
    path = _STEP13_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_reward_mod = _load("step13_reward_model", "reward_model.py")

RewardModel = _reward_mod.RewardModel
create_reward_model = _reward_mod.create_reward_model
