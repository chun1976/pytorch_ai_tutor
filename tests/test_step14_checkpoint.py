#!/usr/bin/env python3
"""
Step 14 checkpoint 测试：PPO / GRPO 训练后保存并重新加载 policy。

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step14_checkpoint.py -q
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from dataclasses import asdict

import torch

# ── 加载 step11 模块（按路径，不与 step12/model.py 冲突）──────────
_STEP11_DIR = pathlib.Path(__file__).parent.parent / "step11"
_step11_model_path = _STEP11_DIR / "model.py"
_spec = importlib.util.spec_from_file_location("step14_ckpt_model", _step11_model_path)
_step11_mod = importlib.util.module_from_spec(_spec)
sys.modules["step14_ckpt_model"] = _step11_mod
_spec.loader.exec_module(_step11_mod)
DecoderOnlyLM = _step11_mod.DecoderOnlyLM
DecoderOnlyLMConfig = _step11_mod.DecoderOnlyLMConfig

_step11_sft_path = _STEP11_DIR / "sft_lora.py"
sys.modules["model"] = _step11_mod
_sft_spec = importlib.util.spec_from_file_location("step14_ckpt_sft", _step11_sft_path)
_sft_mod = importlib.util.module_from_spec(_sft_spec)
sys.modules["step14_ckpt_sft"] = _sft_mod
_sft_spec.loader.exec_module(_sft_mod)
del sys.modules["model"]
SimpleTokenizer = _sft_mod.SimpleTokenizer

# ── 加载 step14 模块 ─────────────────────────────────────────────
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "step14"))
import ppo_train  # noqa: E402
import grpo_train  # noqa: E402


# ================================================================
# 1. PPO Checkpoint 测试
# ================================================================
class TestPPOCheckpoint:
    def _make_trainer(self, tmp_path: pathlib.Path, steps: int = 2) -> ppo_train.PPOTrainer:
        """用极小配置创建 PPOTrainer，写入 tmp_path。"""
        pref = tmp_path / "preferences.jsonl"
        pref.write_text(
            json.dumps({"prompt": "翻译：\n\n输出：", "chosen": "答案是对的。", "rejected": "错误答案"})
            + "\n"
            + json.dumps({"prompt": "总结：\n\n输出：", "chosen": "总之就是这样。", "rejected": "不知道"}),
            encoding="utf-8",
        )
        monkey = _MonkeyPatch()
        monkey.patch(ppo_train, "PREF_DATA", pref)

        tok = SimpleTokenizer()
        tok.train_char_level(["翻译：\n\n输出：", "答案是对的。", "总结：\n\n输出：", "总之就是这样。"])
        cfg = ppo_train.PPOConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=50, max_seq_len=16,
            steps=steps, batch_prompts=2, max_new_tokens=4,
            lr=1e-3, k_epochs=1, clip_eps=0.2, kl_coef=0.01,
            reward="rule", device="cpu", seed=42,
            out_dir=str(tmp_path),
            checkpoint_dir="checkpoints",
        )
        return ppo_train.PPOTrainer(cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："])

    def test_ppo_checkpoint_files_exist(self, tmp_path: pathlib.Path) -> None:
        trainer = self._make_trainer(tmp_path, steps=2)
        trainer.train()
        cp_dir = tmp_path / "checkpoints"
        assert (cp_dir / "ppo.pt").exists(), "ppo.pt 未生成"
        assert (cp_dir / "ppo_best.pt").exists(), "ppo_best.pt 未生成"

    def test_ppo_checkpoint_keys(self, tmp_path: pathlib.Path) -> None:
        trainer = self._make_trainer(tmp_path, steps=2)
        trainer.train()
        ckpt = torch.load(tmp_path / "checkpoints" / "ppo.pt", map_location="cpu", weights_only=False)
        expected_keys = {
            "model_state_dict", "config", "model_config", "step",
            "final_metrics", "sft_checkpoint", "tokenizer",
        }
        assert expected_keys.issubset(ckpt.keys()), f"缺少 keys: {expected_keys - set(ckpt.keys())}"
        assert ckpt["tokenizer"] == "step11-char"
        assert isinstance(ckpt["step"], int)
        assert isinstance(ckpt["model_config"], dict)
        for k in ("d_model", "n_heads", "n_layers", "vocab_size", "max_seq_len"):
            assert k in ckpt["model_config"], f"model_config 缺少 {k}"
        assert isinstance(ckpt["final_metrics"], dict)
        for k in ("mean_reward", "approx_kl", "entropy", "clip_frac"):
            assert k in ckpt["final_metrics"], f"final_metrics 缺少 {k}"

    def test_ppo_load_reproduces_logits(self, tmp_path: pathlib.Path) -> None:
        trainer = self._make_trainer(tmp_path, steps=2)
        trainer.train()
        policy_orig = trainer.policy
        policy_orig.eval()

        policy_loaded, ckpt = ppo_train.load_policy_checkpoint(
            tmp_path / "checkpoints" / "ppo.pt", device="cpu"
        )
        policy_loaded.eval()

        # 同一输入应产生相同 logits
        with torch.no_grad():
            x = torch.randint(1, 49, (1, 8))
            out_orig = policy_orig(x)
            out_loaded = policy_loaded(x)
        assert torch.allclose(out_orig["logits"], out_loaded["logits"], atol=1e-6)

    def test_ppo_best_has_higher_reward(self, tmp_path: pathlib.Path) -> None:
        """best checkpoint 的 mean_reward 应 >= latest 的（至少不差）。"""
        trainer = self._make_trainer(tmp_path, steps=4)
        trainer.train()
        latest = torch.load(tmp_path / "checkpoints" / "ppo.pt", map_location="cpu", weights_only=False)
        best = torch.load(tmp_path / "checkpoints" / "ppo_best.pt", map_location="cpu", weights_only=False)
        assert best["final_metrics"]["mean_reward"] >= latest["final_metrics"]["mean_reward"] - 1e-6

    def test_ppo_checkpoint_dir_cli(self, tmp_path: pathlib.Path) -> None:
        """--checkpoint-dir 应被 CLI 正确使用。"""
        pref = tmp_path / "preferences.jsonl"
        pref.write_text(
            json.dumps({"prompt": "翻译：\n\n输出：", "chosen": "答案。", "rejected": "错"}) + "\n"
            + json.dumps({"prompt": "总结：\n\n输出：", "chosen": "总。", "rejected": "？"}),
            encoding="utf-8",
        )
        monkey = _MonkeyPatch()
        monkey.patch(ppo_train, "PREF_DATA", pref)

        tok = SimpleTokenizer()
        tok.train_char_level(["翻译：\n\n输出：", "答案。", "总结：\n\n输出：", "总。"])
        custom_dir = str(tmp_path / "my_ckpt")
        cfg = ppo_train.PPOConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=50, max_seq_len=16,
            steps=2, batch_prompts=2, max_new_tokens=4,
            lr=1e-3, k_epochs=1, clip_eps=0.2, kl_coef=0.01,
            reward="rule", device="cpu", seed=42,
            out_dir=str(tmp_path),
            checkpoint_dir=custom_dir,
        )
        trainer = ppo_train.PPOTrainer(cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："])
        trainer.train()
        assert (tmp_path / custom_dir / "ppo.pt").exists()
        assert (tmp_path / custom_dir / "ppo_best.pt").exists()


# ================================================================
# 2. GRPO Checkpoint 测试
# ================================================================
class TestGRPOCheckpoint:
    def _make_trainer(self, tmp_path: pathlib.Path, steps: int = 2) -> grpo_train.GRPOTrainer:
        pref = tmp_path / "preferences.jsonl"
        pref.write_text(
            json.dumps({"prompt": "翻译：\n\n输出：", "chosen": "答案是对的。", "rejected": "错误答案"})
            + "\n"
            + json.dumps({"prompt": "总结：\n\n输出：", "chosen": "总之就是这样。", "rejected": "不知道"}),
            encoding="utf-8",
        )
        monkey = _MonkeyPatch()
        monkey.patch(grpo_train, "PREF_DATA", pref)

        tok = SimpleTokenizer()
        tok.train_char_level(["翻译：\n\n输出：", "答案是对的。", "总结：\n\n输出：", "总之就是这样。"])
        cfg = grpo_train.GRPOConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=50, max_seq_len=16,
            steps=steps, batch_prompts=2, group_size=2, max_new_tokens=4,
            lr=1e-3, k_epochs=1, clip_eps=0.2, kl_coef=0.01,
            reward="rule", device="cpu", seed=42,
            out_dir=str(tmp_path),
            checkpoint_dir="checkpoints",
        )
        return grpo_train.GRPOTrainer(cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："])

    def test_grpo_checkpoint_files_exist(self, tmp_path: pathlib.Path) -> None:
        trainer = self._make_trainer(tmp_path, steps=2)
        trainer.train()
        cp_dir = tmp_path / "checkpoints"
        assert (cp_dir / "grpo.pt").exists(), "grpo.pt 未生成"
        assert (cp_dir / "grpo_best.pt").exists(), "grpo_best.pt 未生成"

    def test_grpo_checkpoint_keys(self, tmp_path: pathlib.Path) -> None:
        trainer = self._make_trainer(tmp_path, steps=2)
        trainer.train()
        ckpt = torch.load(tmp_path / "checkpoints" / "grpo.pt", map_location="cpu", weights_only=False)
        expected_keys = {
            "model_state_dict", "config", "model_config", "step",
            "final_metrics", "sft_checkpoint", "tokenizer",
        }
        assert expected_keys.issubset(ckpt.keys()), f"缺少 keys: {expected_keys - set(ckpt.keys())}"
        assert ckpt["tokenizer"] == "step11-char"

    def test_grpo_load_reproduces_logits(self, tmp_path: pathlib.Path) -> None:
        trainer = self._make_trainer(tmp_path, steps=2)
        trainer.train()
        policy_loaded, ckpt = grpo_train.load_policy_checkpoint(
            tmp_path / "checkpoints" / "grpo.pt", device="cpu"
        )
        policy_loaded.eval()

        with torch.no_grad():
            x = torch.randint(1, 49, (1, 8))
            out_orig = trainer.policy(x)
            out_loaded = policy_loaded(x)
        assert torch.allclose(out_orig["logits"], out_loaded["logits"], atol=1e-6)

    def test_grpo_best_has_higher_reward(self, tmp_path: pathlib.Path) -> None:
        trainer = self._make_trainer(tmp_path, steps=4)
        trainer.train()
        latest = torch.load(tmp_path / "checkpoints" / "grpo.pt", map_location="cpu", weights_only=False)
        best = torch.load(tmp_path / "checkpoints" / "grpo_best.pt", map_location="cpu", weights_only=False)
        assert best["final_metrics"]["mean_reward"] >= latest["final_metrics"]["mean_reward"] - 1e-6

    def test_grpo_checkpoint_dir_cli(self, tmp_path: pathlib.Path) -> None:
        pref = tmp_path / "preferences.jsonl"
        pref.write_text(
            json.dumps({"prompt": "翻译：\n\n输出：", "chosen": "答案。", "rejected": "错"}) + "\n"
            + json.dumps({"prompt": "总结：\n\n输出：", "chosen": "总。", "rejected": "？"}),
            encoding="utf-8",
        )
        monkey = _MonkeyPatch()
        monkey.patch(grpo_train, "PREF_DATA", pref)

        tok = SimpleTokenizer()
        tok.train_char_level(["翻译：\n\n输出：", "答案。", "总结：\n\n输出：", "总。"])
        custom_dir = str(tmp_path / "my_ckpt")
        cfg = grpo_train.GRPOConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=50, max_seq_len=16,
            steps=2, batch_prompts=2, group_size=2, max_new_tokens=4,
            lr=1e-3, k_epochs=1, clip_eps=0.2, kl_coef=0.01,
            reward="rule", device="cpu", seed=42,
            out_dir=str(tmp_path),
            checkpoint_dir=custom_dir,
        )
        trainer = grpo_train.GRPOTrainer(cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："])
        trainer.train()
        assert (tmp_path / custom_dir / "grpo.pt").exists()
        assert (tmp_path / custom_dir / "grpo_best.pt").exists()


# ================================================================
# 3. 共享工具
# ================================================================
class _MonkeyPatch:
    """临时替换模块属性，exit 时恢复。"""

    def __init__(self) -> None:
        self._patches: list[tuple[Any, str, Any]] = []

    def patch(self, mod: Any, attr: str, value: Any) -> None:
        old = getattr(mod, attr, None)
        setattr(mod, attr, value)
        self._patches.append((mod, attr, old))

    def restore(self) -> None:
        for mod, attr, old in self._patches:
            if old is None:
                delattr(mod, attr)
            else:
                setattr(mod, attr, old)

    def __enter__(self) -> "_MonkeyPatch":
        return self

    def __exit__(self, *args: object) -> None:
        self.restore()


# ================================================================
# 运行入口
# ================================================================
if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
