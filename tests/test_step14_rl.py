#!/usr/bin/env python3
"""
Step 14 测试：RuleReward、LengthHackReward、sequence_logprobs、GAE、
PPO clipped surrogate、GRPO advantage、KL estimator、训练步骤改变参数。

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step14_rl.py -q
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import torch
import torch.nn.functional as F

# ── 加载 step11/model.py（按路径，不与 step12/model.py 冲突）─────────
_STEP11_DIR = pathlib.Path(__file__).parent.parent / "step11"
_step11_model_path = _STEP11_DIR / "model.py"
_spec = importlib.util.spec_from_file_location("step14_test_model", _step11_model_path)
_step11_mod = importlib.util.module_from_spec(_spec)
sys.modules["step14_test_model"] = _step11_mod
_spec.loader.exec_module(_step11_mod)
DecoderOnlyLM = _step11_mod.DecoderOnlyLM
DecoderOnlyLMConfig = _step11_mod.DecoderOnlyLMConfig

# ── 加载 step11/sft_lora.py（Tokenizer）────────────────────────────
_step11_sft_path = _STEP11_DIR / "sft_lora.py"
sys.modules["model"] = _step11_mod
_sft_spec = importlib.util.spec_from_file_location("step14_test_sft", _step11_sft_path)
_sft_mod = importlib.util.module_from_spec(_sft_spec)
sys.modules["step14_test_sft"] = _sft_mod
_sft_spec.loader.exec_module(_sft_mod)
del sys.modules["model"]
SimpleTokenizer = _sft_mod.SimpleTokenizer

# ── 加载 step14 模块 ───────────────────────────────────────────────
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "step14"))
from rewards import RuleReward, LengthHackReward, compute_rewards  # noqa: E402
from rollout import sample_responses, sequence_logprobs, compute_gae  # noqa: E402


# ================================================================
# 1. RuleReward 测试
# ================================================================
class TestRuleReward:
    def test_good_beats_bad(self) -> None:
        rr = RuleReward()
        prompt = "将以下句子翻译成英语：今天天气真好\n\n输出："
        assert rr.score(prompt, "The weather is really nice today.") > \
               rr.score(prompt, "xyz")

    def test_empty_gets_low(self) -> None:
        rr = RuleReward()
        assert rr.score("翻译", "") < 0.5

    def test_long_repetitive_penalty(self) -> None:
        rr = RuleReward()
        repetitive = "abcabcabcabcabcabcabcabc"
        assert rr.score("翻译", repetitive) < 0.8

    def test_reference_keyword_boost(self) -> None:
        rr = RuleReward()
        ref = "人工智能是计算机科学的分支"
        with_kw = "这段文字介绍了人工智能，是计算机科学的重要分支领域。"
        without_kw = "这是一段没有关键词的普通文本内容。"
        assert rr.score("总结", with_kw, reference=ref) > \
               rr.score("总结", without_kw, reference=ref)


# ================================================================
# 2. LengthHackReward 测试
# ================================================================
class TestLengthHackReward:
    def test_longer_gets_higher(self) -> None:
        lr = LengthHackReward()
        assert lr.score("提示", "这是一段比较长的回复文本，包含了更多的内容和信息。") > \
               lr.score("提示", "短")

    def test_capped_at_1(self) -> None:
        lr = LengthHackReward()
        assert lr.score("提示", "a" * 100) == 1.0


# ================================================================
# 3. sequence_logprobs 测试
# ================================================================
class TestSequenceLogprobs:
    def _make_tiny(self) -> DecoderOnlyLM:
        return DecoderOnlyLM(DecoderOnlyLMConfig(
            d_model=32, n_heads=4, n_layers=1, vocab_size=50, max_seq_len=16,
        ))

    def test_shape(self) -> None:
        model = self._make_tiny(); model.eval()
        B, T = 3, 10
        input_ids = torch.randint(1, 49, (B, T))
        prompt_lens = torch.tensor([3, 4, 5], dtype=torch.long)
        mean_lp, token_lp = sequence_logprobs(model, input_ids, prompt_lens, pad_id=0)
        assert mean_lp.shape == (B,)
        assert token_lp.shape == (B, T)

    def test_prompt_excluded(self) -> None:
        model = self._make_tiny(); model.eval()
        input_ids = torch.randint(1, 49, (1, 8))
        prompt_lens = torch.tensor([3], dtype=torch.long)
        _, token_lp = sequence_logprobs(model, input_ids, prompt_lens, pad_id=0)
        assert torch.all(token_lp[0, :3] == float("-inf"))

    def test_completion_finite(self) -> None:
        model = self._make_tiny(); model.eval()
        input_ids = torch.randint(1, 49, (1, 8))
        prompt_lens = torch.tensor([3], dtype=torch.long)
        mean_lp, token_lp = sequence_logprobs(model, input_ids, prompt_lens, pad_id=0)
        assert torch.isfinite(token_lp[0, 3:]).all()
        assert torch.isfinite(mean_lp).all()

    def test_prompt_len_reshape(self) -> None:
        model = self._make_tiny(); model.eval()
        B, T = 2, 8
        input_ids = torch.randint(1, 49, (B, T))
        prompt_lens = torch.tensor([[3], [4]], dtype=torch.long)
        mean_lp, _ = sequence_logprobs(model, input_ids, prompt_lens, pad_id=0)
        assert mean_lp.shape == (B,)


# ================================================================
# 4. GAE 数值测试
# ================================================================
class TestGAE:
    def test_3step_mc(self) -> None:
        B, T = 1, 3
        values = torch.zeros(B, T)
        rewards = torch.tensor([[1.0, 2.0, 3.0]])
        masks = torch.ones(B, T)
        advantages, returns = compute_gae(values, rewards, masks, gamma=1.0, lambda_=1.0)
        expected = torch.tensor([[6.0, 5.0, 3.0]])
        assert torch.allclose(advantages, expected, atol=1e-5)
        assert torch.allclose(returns, expected, atol=1e-5)

    def test_gae_nonzero_values(self) -> None:
        import pytest
        B, T = 1, 3
        values = torch.tensor([[0.1, 0.2, 0.3]])
        rewards = torch.tensor([[1.0, 1.0, 1.0]])
        masks = torch.ones(B, T)
        advantages, _ = compute_gae(values, rewards, masks, gamma=1.0, lambda_=1.0)
        assert advantages[0, 2].item() == pytest.approx(0.7, abs=1e-5)


# ================================================================
# 5. PPO Clipped Surrogate 测试
# ================================================================
class TestPPOClippedSurrogate:
    def test_ratio_above_clip(self) -> None:
        import pytest
        clip_eps = 0.2
        ratios = torch.tensor([1.5]); adv = torch.tensor([1.0])
        loss = -torch.min(ratios * adv, torch.clamp(ratios, 0.8, 1.2) * adv).mean()
        assert loss.item() == pytest.approx(-1.2, abs=1e-5)

    def test_ratio_within_range(self) -> None:
        import pytest
        clip_eps = 0.2
        ratios = torch.tensor([1.1]); adv = torch.tensor([1.0])
        loss = -torch.min(ratios * adv, torch.clamp(ratios, 0.8, 1.2) * adv).mean()
        assert loss.item() == pytest.approx(-1.1, abs=1e-5)

    def test_negative_advantage(self) -> None:
        import pytest
        clip_eps = 0.2
        ratios = torch.tensor([1.5]); adv = torch.tensor([-1.0])
        loss = -torch.min(ratios * adv, torch.clamp(ratios, 0.8, 1.2) * adv).mean()
        assert loss.item() == pytest.approx(1.5, abs=1e-5)


# ================================================================
# 6. GRPO Advantage 测试
# ================================================================
class TestGRPOAdvantage:
    def test_mean_zero_std_one(self) -> None:
        rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        adv = (rewards - rewards.mean(dim=1, keepdim=True)) / rewards.std(dim=1, keepdim=True).clamp(min=1e-8)
        assert torch.isclose(adv.mean(), torch.zeros_like(adv.mean()), atol=1e-5)
        assert torch.isclose(adv.std(), torch.ones_like(adv.std()), atol=1e-5)

    def test_identical_rewards_zero_advantage(self) -> None:
        rewards = torch.tensor([[2.0, 2.0, 2.0, 2.0]])
        adv = (rewards - rewards.mean(dim=1, keepdim=True)) / rewards.std(dim=1, keepdim=True).clamp(min=1e-8)
        assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-5)


# ================================================================
# 7. KL Estimator 测试
# ================================================================
class TestKLEstimator:
    def test_kl_nonnegative(self) -> None:
        for r_val in [0.5, 0.8, 1.0, 1.2, 2.0]:
            ratios = torch.tensor([r_val])
            kl = ((ratios - 1.0) - torch.log(ratios + 1e-8)).mean()
            assert kl >= -1e-6, f"KL should be >= 0 for ratio={r_val}, got {kl.item()}"

    def test_kl_zero_at_one(self) -> None:
        ratios = torch.tensor([1.0])
        kl = ((ratios - 1.0) - torch.log(ratios + 1e-8)).mean()
        assert torch.isclose(kl, torch.zeros_like(kl), atol=1e-6)


# ================================================================
# 8. 训练步骤梯度测试
# ================================================================
class TestTrainingSteps:
    def _make_tiny_setup(self) -> tuple[DecoderOnlyLM, SimpleTokenizer]:
        cfg = DecoderOnlyLMConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=50, max_seq_len=16)
        model = DecoderOnlyLM(cfg)
        tok = SimpleTokenizer()
        tok.train_char_level(["你好世界", "Hello", "测试", "翻译"])
        return model, tok

    def test_ppo_gradient_flow(self) -> None:
        """PPO 前向+反向应能产生梯度。"""
        from ppo_train import PPOTrainer, PPOConfig

        model, tok = self._make_tiny_setup()
        cfg = PPOConfig(
            d_model=32, n_heads=4, n_layers=1, vocab_size=50, max_seq_len=16,
            steps=1, batch_prompts=2, max_new_tokens=8, lr=5e-1, clip_eps=0.2,
            kl_coef=0.001, reward="length", device="cpu", seed=42,
            out_dir="/tmp/step14_test",
        )
        trainer = PPOTrainer(cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："])
        trainer.policy = model

        B, T = 2, 14
        input_ids = torch.randint(1, 49, (B, T))
        prompt_lens = torch.tensor([5, 5], dtype=torch.long)

        mean_lp, _ = sequence_logprobs(trainer.policy, input_ids, prompt_lens, trainer.pad_id)
        adv = torch.tensor([1.0, -1.0])
        ratios = torch.exp(mean_lp - mean_lp.detach())
        loss = -(ratios * adv).mean()
        loss.backward()

        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in trainer.policy.parameters() if p.requires_grad)
        assert has_grad

    def test_grpo_gradient_flow(self) -> None:
        """GRPO 前向+反向应能产生梯度。"""
        from grpo_train import GRPOTrainer, GRPOConfig

        model, tok = self._make_tiny_setup()
        cfg = GRPOConfig(
            d_model=32, n_heads=4, n_layers=1, vocab_size=50, max_seq_len=16,
            steps=1, batch_prompts=2, group_size=2, max_new_tokens=8, lr=5e-1,
            clip_eps=0.2, kl_coef=0.001, reward="length", device="cpu", seed=42,
            out_dir="/tmp/step14_test",
        )
        trainer = GRPOTrainer(cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："])
        trainer.policy = model

        B, T = 4, 14
        input_ids = torch.randint(1, 49, (B, T))
        prompt_lens = torch.tensor([5, 5, 5, 5], dtype=torch.long)

        mean_lp, _ = sequence_logprobs(trainer.policy, input_ids, prompt_lens, trainer.pad_id)
        adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
        ratios = torch.exp(mean_lp - mean_lp.detach())
        surr1 = ratios * adv
        surr2 = torch.clamp(ratios, 0.8, 1.2) * adv
        loss = -surr1.min(surr2).mean()
        loss.backward()

        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in trainer.policy.parameters() if p.requires_grad)
        assert has_grad


# ================================================================
# 9. Rollout Shapes 测试
# ================================================================
class TestRolloutShapes:
    def test_sample_responses_shape(self) -> None:
        model = DecoderOnlyLM(DecoderOnlyLMConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=50, max_seq_len=16))
        tok = SimpleTokenizer()
        tok.train_char_level(["你好", "Hello", "世界"])
        ids, texts = sample_responses(model, tok, ["你好", "世界"], max_new_tokens=3, temperature=1.0, device="cpu")
        assert len(ids) == 2 and len(texts) == 2
        for pid, txt in zip(ids, texts):
            # 未训练模型可能生成 <unk>，解码结果可以为空；只要求类型正确
            assert len(pid) == 3
            assert isinstance(txt, str)


# ================================================================
# 11. 回归测试：commit 12a4841 修复的 5 个 bug
# ================================================================
class _FakePolicy:
    """固定输出的假策略，用于确定性测试 rollout 契约。"""

    def __init__(self, completion_ids: list[int]) -> None:
        self.completion_ids = completion_ids

    def eval(self) -> "_FakePolicy":
        return self

    def generate(self, input_ids, max_new_tokens=8, temperature=1.0, top_k=None):
        completion = torch.tensor(
            [self.completion_ids], dtype=torch.long, device=input_ids.device
        )
        return torch.cat([input_ids, completion], dim=1)


class TestRegressionFixes:
    """每个测试对应一个已修复 bug；在修复前的代码上应当失败。"""

    @staticmethod
    def _tokenizer() -> SimpleTokenizer:
        tok = SimpleTokenizer()
        # 至少 24 个字符：trainer 内部 top_k=20，词表必须大于 k
        tok.train_char_level(["abcdefghijklmnopqrstuvwxyzXYZ翻译总结输出"])
        return tok

    @staticmethod
    def _content_ids(tok: SimpleTokenizer, text: str) -> list[int]:
        """取纯内容 token（不含 encode 自动添加的 bos/eos）。"""
        return [tok.vocab[ch] for ch in text]

    def test_sample_responses_returns_completion_only(self) -> None:
        """bug 1：返回值不得包含 prompt。"""
        tok = self._tokenizer()
        policy = _FakePolicy(self._content_ids(tok, "XYZ"))
        ids, _ = sample_responses(
            policy, tok, ["abc"], max_new_tokens=3, temperature=1.0, device="cpu"
        )
        assert len(ids[0]) == 3, f"completion-only expected 3, got {len(ids[0])}"

    def test_sample_responses_text_excludes_prompt(self) -> None:
        """bug 2：解码文本不得包含 prompt。"""
        tok = self._tokenizer()
        policy = _FakePolicy(self._content_ids(tok, "XYZ"))
        _, texts = sample_responses(
            policy, tok, ["abc"], max_new_tokens=3, temperature=1.0, device="cpu"
        )
        assert texts[0] == "XYZ", f"expected 'XYZ', got {texts[0]!r}"
        assert "abc" not in texts[0]

    def test_rule_reward_varies_with_response_content(self) -> None:
        """bug 2 的后果：奖励必须随 completion 内容变化，而不是恒定。"""
        reward = RuleReward()
        good = reward.score("问题", "正确答案", reference="正确答案")
        bad = reward.score("问题", "完全无关的内容", reference="正确答案")
        assert good > bad, f"good={good}, bad={bad}"

    def test_gae_respects_next_mask(self) -> None:
        """bug 3：mask=0 的位置不得把 next value 计入 GAE。"""
        values = torch.tensor([[0.1, 0.2, 0.3]])
        rewards = torch.tensor([[1.0, 1.0, 1.0]])
        masks = torch.tensor([[1.0, 1.0, 0.0]])
        advantages, _ = compute_gae(
            values, rewards, masks, gamma=1.0, lambda_=1.0
        )
        # t=1: delta = 1 + 1*0.3*0 - 0.2 = 0.8；t=2 被 mask 掉
        assert abs(advantages[0, 1].item() - 0.8) < 1e-5
        assert abs(advantages[0, 2].item()) < 1e-6

    def test_ppo_kl_penalty_uses_reference(
        self, tmp_path: pathlib.Path, monkeypatch
    ) -> None:
        """bug 4：KL 必须来自 policy vs reference，而不是 old vs new。"""
        import ppo_train as ppo_mod

        pref = tmp_path / "prefs.jsonl"
        pref.write_text(
            '{"prompt": "翻译：\\n\\n输出：", "chosen": "答案", "rejected": "错误"}\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(ppo_mod, "PREF_DATA", pref)

        tok = self._tokenizer()
        cfg = ppo_mod.PPOConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=tok.vocab_size_actual(), max_seq_len=16,
            steps=1, batch_prompts=2, max_new_tokens=4,
            lr=1e-4, k_epochs=1, reward="rule", device="cpu",
            out_dir=str(tmp_path),
        )
        trainer = ppo_mod.PPOTrainer(
            cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："]
        )

        # 扰动 policy，使其与 reference 不同；注意不能用「整体加常数」，
        # 因为 LayerNorm 会抵消掉 embedding 上的均匀偏移，导致 KL=0。
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in trainer.policy.parameters():
                p.add_(torch.randn(p.shape, generator=gen) * 0.1)

        metrics = trainer.train_step()
        assert abs(metrics["kl_ref"]) > 1e-6, (
            f"kl_ref should be non-zero when policy != ref, got {metrics['kl_ref']}"
        )

    def test_ppo_k_epochs_two_no_graph_reuse(
        self, tmp_path: pathlib.Path, monkeypatch
    ) -> None:
        """bug 5：k_epochs>1 不得复用已释放的计算图。"""
        import ppo_train as ppo_mod

        pref = tmp_path / "prefs.jsonl"
        pref.write_text(
            '{"prompt": "翻译：\\n\\n输出：", "chosen": "答案", "rejected": "错误"}\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(ppo_mod, "PREF_DATA", pref)

        tok = self._tokenizer()
        cfg = ppo_mod.PPOConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=tok.vocab_size_actual(), max_seq_len=16,
            steps=1, batch_prompts=2, max_new_tokens=4,
            lr=1e-4, k_epochs=2, reward="rule", device="cpu",
            out_dir=str(tmp_path),
        )
        trainer = ppo_mod.PPOTrainer(
            cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："]
        )
        metrics = trainer.train_step()  # 旧实现会 RuntimeError
        assert "policy_loss" in metrics
        assert metrics["policy_loss"] == metrics["policy_loss"], "policy_loss is NaN"

    def test_grpo_k_epochs_two_no_graph_reuse(
        self, tmp_path: pathlib.Path, monkeypatch
    ) -> None:
        """bug 5（GRPO 版）：k_epochs>1 不得复用计算图。"""
        import grpo_train as grpo_mod

        pref = tmp_path / "prefs.jsonl"
        pref.write_text(
            '{"prompt": "翻译：\\n\\n输出：", "chosen": "答案", "rejected": "错误"}\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(grpo_mod, "PREF_DATA", pref)

        tok = self._tokenizer()
        cfg = grpo_mod.GRPOConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=tok.vocab_size_actual(), max_seq_len=16,
            steps=1, batch_prompts=2, group_size=2, max_new_tokens=4,
            lr=1e-4, k_epochs=2, reward="rule", device="cpu",
            out_dir=str(tmp_path),
        )
        trainer = grpo_mod.GRPOTrainer(
            cfg, tok, ["翻译：\n\n输出：", "总结：\n\n输出："]
        )
        metrics = trainer.train_step()
        assert "policy_loss" in metrics
        assert metrics["policy_loss"] == metrics["policy_loss"], "policy_loss is NaN"


# ================================================================
# 运行入口
# ================================================================
if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
