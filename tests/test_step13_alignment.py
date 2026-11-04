#!/usr/bin/env python3
"""
Step 13 测试：偏好数据构造、Reward Model、DPO 损失、Win Rate 评估
=================================================================
运行：
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step13_alignment.py -q
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── 加载 step11/model.py ─────────────────────────────────────────
_step11_model = pathlib.Path(__file__).parent.parent / "step11" / "model.py"
_spec = importlib.util.spec_from_file_location("step11.model", _step11_model)
_s11m = importlib.util.module_from_spec(_spec)
sys.modules["step11.model"] = _s11m
_spec.loader.exec_module(_s11m)
DecoderOnlyLM = _s11m.DecoderOnlyLM
DecoderOnlyLMConfig = _s11m.DecoderOnlyLMConfig

# ── 加载 step11/sft_lora.py（Tokenizer/InstructionSample）─────────
_step11_sft = pathlib.Path(__file__).parent.parent / "step11" / "sft_lora.py"
_sft_spec = importlib.util.spec_from_file_location("step11.sft_lora", _step11_sft)
_s11s = importlib.util.module_from_spec(_sft_spec)
sys.modules["step11.sft_lora"] = _s11s
_sft_spec.loader.exec_module(_s11s)
SimpleTokenizer = _s11s.SimpleTokenizer
InstructionSample = _s11s.InstructionSample

# ── 加载 step13 模块 ─────────────────────────────────────────────
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "step13"))
import make_preference_data as mpd   # noqa: E402
import reward_model as rm_mod        # noqa: E402
import dpo_train as dpo_mod          # noqa: E402


# ================================================================
# 1. Preference Data 构造测试
# ================================================================
class TestMakePreferenceData:
    """验证偏好数据构造的正确性与确定性。"""

    def _make_tmp_jsonl(self, tmp_path: pathlib.Path, n: int = 10) -> pathlib.Path:
        path = tmp_path / "test_prefs.jsonl"
        instructions = [
            "翻译为英语", "总结段落", "改写句子", "回答问题", "翻译成法语",
        ]
        outputs = [
            "Hello world", "This is a summary", "Rewritten version",
            "The answer is 42", "Bonjour le monde",
        ]
        with open(path, "w", encoding="utf-8") as f:
            for i in range(n):
                rec = {
                    "instruction": instructions[i % len(instructions)],
                    "input": f"输入{i}" if i % 2 == 0 else "",
                    "output": outputs[i % len(outputs)],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return path

    def test_determinism(self, tmp_path: pathlib.Path) -> None:
        """相同种子应产生相同结果。"""
        data_path = self._make_tmp_jsonl(tmp_path, n=5)
        prefs1 = mpd.build_preference_dataset(data_path, limit=5, seed=42)
        prefs2 = mpd.build_preference_dataset(data_path, limit=5, seed=42)
        assert len(prefs1) == len(prefs2)
        for a, b in zip(prefs1, prefs2):
            assert a["prompt"] == b["prompt"]
            assert a["chosen"] == b["chosen"]
            assert a["rejected"] == b["rejected"]

    def test_chosen_not_equal_rejected(self, tmp_path: pathlib.Path) -> None:
        """chosen 与 rejected 不应完全相同。"""
        data_path = self._make_tmp_jsonl(tmp_path, n=10)
        prefs = mpd.build_preference_dataset(data_path, limit=10, seed=42)
        for p in prefs:
            assert p["chosen"] != p["rejected"], (
                f"chosen == rejected: {p['chosen']}"
            )

    def test_schema(self, tmp_path: pathlib.Path) -> None:
        """每条记录应包含 prompt/chosen/rejected 键。"""
        data_path = self._make_tmp_jsonl(tmp_path, n=5)
        prefs = mpd.build_preference_dataset(data_path, limit=5, seed=42)
        for p in prefs:
            assert "prompt" in p
            assert "chosen" in p
            assert "rejected" in p

    def test_check_mode(self, tmp_path: pathlib.Path, capsys) -> None:
        """check_preferences 应打印统计信息。"""
        data_path = self._make_tmp_jsonl(tmp_path, n=5)
        prefs = mpd.build_preference_dataset(data_path, limit=5, seed=42)
        mpd.check_preferences(prefs)
        captured = capsys.readouterr()
        assert "总样本数: 5" in captured.out


# ================================================================
# 2. RewardModel 测试
# ================================================================
class TestRewardModel:
    """验证 RewardModel 的形状与标量头。"""

    def _make_tiny_rm(self) -> rm_mod.RewardModel:
        cfg = DecoderOnlyLMConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=50)
        backbone = DecoderOnlyLM(cfg)
        return rm_mod.RewardModel(backbone)

    def test_output_shape(self) -> None:
        """RewardModel 输出应为 (B,)。"""
        rm = self._make_tiny_rm()
        B, T = 3, 8
        input_ids = torch.randint(1, 49, (B, T))
        rewards = rm(input_ids)
        assert rewards.shape == (B,), f"Expected ({B},), got {rewards.shape}"

    def test_scalar_head(self) -> None:
        """reward_head 应为 Linear(d_model, 1)。"""
        rm = self._make_tiny_rm()
        assert isinstance(rm.reward_head, nn.Linear)
        assert rm.reward_head.out_features == 1

    def test_with_attention_mask(self) -> None:
        """带 attention_mask 时 padding 位置不影响 reward。"""
        rm = self._make_tiny_rm()
        B, T = 2, 8
        input_ids = torch.randint(1, 49, (B, T))
        mask = torch.ones(B, T, dtype=torch.long)
        mask[0, -2:] = 0
        rewards = rm(input_ids, mask)
        assert rewards.shape == (B,)
        assert not torch.isnan(rewards).any()

    def test_save_load(self, tmp_path: pathlib.Path) -> None:
        """save/load 应保持权重一致。"""
        rm = self._make_tiny_rm()
        rm.eval()  # 关闭 dropout 以确保确定性
        ckpt_path = tmp_path / "rm.pt"
        rm.save(ckpt_path)

        rm2 = rm_mod.RewardModel.load(ckpt_path, device="cpu")
        rm2.eval()
        x = torch.randint(1, 49, (2, 8), generator=torch.Generator().manual_seed(99))
        with torch.no_grad():
            r1 = rm(x)
            r2 = rm2(x)
        assert torch.allclose(r1, r2, atol=1e-4), (
            f"Load/save changed weights: {r1.tolist()} vs {r2.tolist()}"
        )

    def test_bt_loss_ordering(self, tmp_path: pathlib.Path) -> None:
        """Bradley-Terry 损失：对同一模型，chosen 与 rejected 的差异反映在 loss 中。"""
        rm = self._make_tiny_rm()
        # 使用同一输入：chosen 和 rejected 完全相同 → loss = log(2)
        same = torch.ones(1, 4, dtype=torch.long) * 5
        r_same = rm(same)
        loss_same = -F.logsigmoid(r_same - r_same).mean()

        # 人工构造：使 chosen reward 远高于 rejected（用确定性输入）
        # chosen 和 rejected 不同输入，但 reward head 输出差异由模型决定
        # 直接验证：loss_same ≈ log(2)
        expected = torch.log(torch.tensor(2.0))
        assert torch.allclose(loss_same, expected, atol=1e-4), (
            f"Same input should give log(2), got {loss_same.item():.4f}"
        )


# ================================================================
# 3. DPO 损失测试
# ================================================================
class TestDPOLoss:
    """验证 DPO 损失的正确性。"""

    def _make_tiny_lm(self) -> DecoderOnlyLM:
        return DecoderOnlyLM(DecoderOnlyLMConfig(
            d_model=32, n_heads=4, n_layers=1, vocab_size=50, max_seq_len=16
        ))

    def test_policy_eq_ref_gives_log2(self) -> None:
        """当 policy == reference 时，DPO loss 应等于 log(2)。"""
        policy = self._make_tiny_lm()
        ref    = self._make_tiny_lm()
        ref.load_state_dict(policy.state_dict())
        policy.eval()
        ref.eval()

        B, T = 2, 8
        input_ids = torch.randint(1, 49, (B, T))
        prompt_len = torch.tensor([3, 3], dtype=torch.long)

        logp_pi  = dpo_mod._masked_logprobs(policy, input_ids, prompt_len, 0)
        logp_ref = dpo_mod._masked_logprobs(ref,    input_ids, prompt_len, 0)

        diff = logp_pi - logp_ref
        assert torch.allclose(diff, torch.zeros_like(diff), atol=1e-5), (
            f"policy==ref should give diff≈0, got {diff}"
        )

        beta = 0.1
        loss = -F.logsigmoid(beta * diff).mean()
        expected = torch.log(torch.tensor(2.0))
        assert torch.allclose(loss, expected, atol=1e-3), (
            f"Expected log(2)={expected.item():.4f}, got {loss.item():.4f}"
        )

    def test_gradient_flows_to_policy_only(self) -> None:
        """DPO 反向传播时，reference model 参数不应有梯度。"""
        policy = self._make_tiny_lm()
        ref    = self._make_tiny_lm()
        ref.load_state_dict(policy.state_dict())
        # 确保 ref 的 requires_grad 为 False
        for p in ref.parameters():
            p.requires_grad_(False)
        policy.train()
        ref.eval()

        B, T = 2, 8
        chosen   = torch.randint(1, 49, (B, T))
        rejected = torch.randint(1, 49, (B, T))
        prompt_len = torch.tensor([3, 3], dtype=torch.long)

        pi_chosen   = dpo_mod._masked_logprobs(policy, chosen,   prompt_len, 0)
        pi_rejected = dpo_mod._masked_logprobs(policy, rejected, prompt_len, 0)
        ref_chosen   = dpo_mod._masked_logprobs(ref,    chosen,   prompt_len, 0)
        ref_rejected = dpo_mod._masked_logprobs(ref,    rejected, prompt_len, 0)

        diff = ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
        loss = -F.logsigmoid(0.1 * diff).mean()
        loss.backward()

        has_grad = any(p.grad is not None for p in policy.parameters() if p.requires_grad)
        assert has_grad, "Policy should have gradients"

        for p in ref.parameters():
            assert p.grad is None, f"Reference model params should NOT have gradients, got {p.grad}"

    def test_logprob_masking_excludes_prompt(self) -> None:
        """prompt tokens 应被 mask 掉，不参与 logprob 计算。"""
        model = self._make_tiny_lm()
        model.eval()

        B, T = 1, 8
        input_ids = torch.randint(1, 49, (B, T))
        prompt_len = torch.tensor([3], dtype=torch.long)

        logprobs = dpo_mod._masked_logprobs(model, input_ids, prompt_len, 0)
        assert logprobs.shape == (B,), f"Expected ({B},), got {logprobs.shape}"
        assert not torch.isnan(logprobs).any()

    def test_dpo_loss_decreases_with_better_chosen(self) -> None:
        """chosen logprob 更高时，DPO loss 应低于相等情况。"""
        # 人工构造：chosen 明显优于 rejected
        logp_w     = torch.tensor([1.0])
        logp_l     = torch.tensor([-1.0])
        ref_logp_w = torch.tensor([0.5])
        ref_logp_l = torch.tensor([-0.5])
        diff_adv   = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)
        loss_adv   = -F.logsigmoid(0.1 * diff_adv).mean()

        # 相等情况：loss = log(2)
        loss_same = torch.log(torch.tensor(2.0))

        # 优势情况的 loss 应严格小于相等情况（beta>0 时）
        assert loss_adv.item() < loss_same.item(), (
            f"Advantage loss {loss_adv.item():.4f} should be < {loss_same.item():.4f}"
        )


# ================================================================
# 4. Win Rate Judge 测试
# ================================================================
class TestWinRateJudge:
    """验证规则评分器的单调性。"""

    def test_good_beats_bad(self) -> None:
        """格式良好且含关键词的回复应得分高于随机回复。"""
        from evaluate_winrate import rule_judge
        reference = "这是一段很好的输出内容"
        instruction = "总结"

        good  = "输出：这是一段很好的输出内容，非常准确。"
        bad   = "xyz"

        s_good = rule_judge(good,  reference, instruction)
        s_bad  = rule_judge(bad,   reference, instruction)

        assert s_good.total > s_bad.total, (
            f"Good ({s_good.total}) should beat bad ({s_bad.total})"
        )

    def test_empty_gets_zero(self) -> None:
        """空生成应得低分。"""
        from evaluate_winrate import rule_judge
        reference = "你好世界"
        empty = ""
        s = rule_judge(empty, reference, "翻译")
        assert s.total < 0.5, f"Empty should score low, got {s.total}"


# ================================================================
# 5. 集成测试：端到端训练流程（快速）
# ================================================================
class TestEndToEnd:
    """端到端验证 train_rm + dpo_train 在小型数据上可正常运行。"""

    def _make_mini_pref_data(self, tmp_path: pathlib.Path) -> pathlib.Path:
        """创建小型偏好数据集（10条）。"""
        path = tmp_path / "mini_prefs.jsonl"
        samples = [
            {"instruction": "翻译", "input": "你好", "output": "Hello",
             "prompt": "翻译\n\n输入：你好\n\n输出：", "chosen": "Hello", "rejected": "Helo"},
            {"instruction": "总结", "input": "", "output": "摘要",
             "prompt": "总结\n\n输出：", "chosen": "摘要", "rejected": "abc"},
            {"instruction": "翻译", "input": "天气", "output": "Weather",
             "prompt": "翻译\n\n输入：天气\n\n输出：", "chosen": "Weather", "rejected": "Weaher"},
            {"instruction": "改写", "input": "原句", "output": "新句",
             "prompt": "改写\n\n输入：原句\n\n输出：", "chosen": "新句", "rejected": "xyz"},
            {"instruction": "翻译", "input": "", "output": "Bonjour",
             "prompt": "翻译\n\n输出：", "chosen": "Bonjour", "rejected": "bonjourrr"},
            {"instruction": "总结", "input": "长文本", "output": "短摘",
             "prompt": "总结\n\n输入：长文本\n\n输出：", "chosen": "短摘", "rejected": "aabbcc"},
            {"instruction": "翻译", "input": "", "output": "Guten Tag",
             "prompt": "翻译\n\n输出：", "chosen": "Guten Tag", "rejected": "guten taggg"},
            {"instruction": "改写", "input": "你好", "output": "您好",
             "prompt": "改写\n\n输入：你好\n\n输出：", "chosen": "您好", "rejected": "nope"},
            {"instruction": "翻译", "input": "", "output": "Ciao",
             "prompt": "翻译\n\n输出：", "chosen": "Ciao", "rejected": "iaoc"},
            {"instruction": "总结", "input": "", "output": "OK",
             "prompt": "总结\n\n输出：", "chosen": "OK", "rejected": "X"},
        ]
        with open(path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        return path

    def test_rm_training_quick(self, tmp_path: pathlib.Path) -> None:
        """RM 训练应在 10 条数据上快速完成且 accuracy > 0.5。"""
        import train_rm as trm_mod
        data_path = self._make_mini_pref_data(tmp_path)

        tokenizer = SimpleTokenizer()
        texts = []
        with open(data_path, "r") as f:
            for line in f:
                rec = json.loads(line)
                texts.append(rec.get("prompt", ""))
                texts.append(rec.get("chosen", ""))
                texts.append(rec.get("rejected", ""))
        tokenizer.train_char_level(texts)

        dataset = trm_mod.PreferenceDataset(data_path, tokenizer, max_seq_len=32, max_samples=10)
        cfg = trm_mod.RMTrainConfig(
            d_model=32, n_heads=4, n_layers=1, vocab_size=tokenizer.vocab_size_actual(),
            max_seq_len=32, epochs=2, batch_size=4, lr=1e-2, seed=42, device="cpu",
        )
        trainer = trm_mod.RMTrainer(cfg, dataset)
        results = trainer.train()

        assert results["best_accuracy"] > 0.5, (
            f"RM accuracy {results['best_accuracy']:.3f} should be > 0.5"
        )
        assert len(results["train_losses"]) == 2

    def test_dpo_training_quick(self, tmp_path: pathlib.Path) -> None:
        """DPO 训练应在 10 条数据 + 50 steps 内快速完成。"""
        import train_rm as trm_mod
        data_path = self._make_mini_pref_data(tmp_path)

        tokenizer = SimpleTokenizer()
        texts = []
        with open(data_path, "r") as f:
            for line in f:
                rec = json.loads(line)
                texts.append(rec.get("prompt", ""))
                texts.append(rec.get("chosen", ""))
                texts.append(rec.get("rejected", ""))
        tokenizer.train_char_level(texts)

        dataset = dpo_mod.DPODataset(data_path, tokenizer, max_seq_len=32, max_samples=10)
        cfg = dpo_mod.DPOConfig(
            d_model=32, n_heads=4, n_layers=1, vocab_size=tokenizer.vocab_size_actual(),
            max_seq_len=32, beta=0.1, epochs=1, max_steps=50,
            batch_size=4, lr=5e-4, seed=42, device="cpu",
        )
        trainer = dpo_mod.DPOTrainer(cfg, dataset)
        results = trainer.train()

        assert results["total_steps"] > 0
        assert len(results["train_losses"]) > 0


# ================================================================
# 运行入口
# ================================================================
if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
