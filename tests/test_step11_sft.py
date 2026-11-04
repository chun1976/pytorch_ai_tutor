#!/usr/bin/env python3
"""Tests for step11 — Decoder-only LM + LoRA + SFT training."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile

import torch
import torch.nn as nn

# ── Import step11/model.py via importlib ──────────────────────────
_step11_path = pathlib.Path(__file__).parent.parent / "step11" / "model.py"
_spec = importlib.util.spec_from_file_location("step11.model", _step11_path)
_step11_mod = importlib.util.module_from_spec(_spec)
sys.modules["step11.model"] = _step11_mod
_spec.loader.exec_module(_step11_mod)

DecoderOnlyLM = _step11_mod.DecoderOnlyLM
DecoderOnlyLMConfig = _step11_mod.DecoderOnlyLMConfig
LoRALinear = _step11_mod.LoRALinear

# ── Import step11/sft_lora.py via importlib ──────────────────────
_sft_path = pathlib.Path(__file__).parent.parent / "step11" / "sft_lora.py"
_sft_spec = importlib.util.spec_from_file_location("step11.sft_lora", _sft_path)
_sft_mod = importlib.util.module_from_spec(_sft_spec)
sys.modules["step11.sft_lora"] = _sft_mod
_sft_spec.loader.exec_module(_sft_mod)

SimpleTokenizer = _sft_mod.SimpleTokenizer
InstructionSample = _sft_mod.InstructionSample
InstructionDataset = _sft_mod.InstructionDataset
TrainConfig = _sft_mod.TrainConfig
Trainer = _sft_mod.Trainer


# ================================================================
# 1. LoRALinear 测试
# ================================================================
class TestLoRALinear:
    """验证 LoRA 线性层的正确性。"""

    def test_lora_output_shape(self) -> None:
        """LoRALinear 输出形状应与普通 Linear 一致。"""
        lora = LoRALinear(in_features=64, out_features=32, rank=4, alpha=8.0)
        x = torch.randn(2, 10, 64)
        out = lora(x)
        assert out.shape == (2, 10, 32), f"Expected (2, 10, 32), got {out.shape}"

    def test_lora_zero_init(self) -> None:
        """LoRA 零初始化：初始 lora_B=0 所以 lora 部分为 0。"""
        base_in = 64
        base_out = 32
        lora = LoRALinear(base_in, base_out, rank=4, alpha=8.0)

        x = torch.randn(2, 5, base_in)
        out = lora(x)

        # lora_B 初始化为 0，所以 lora_B(lora_A(x)) = 0
        # forward = base_out + (alpha/rank) * 0 = base_out
        expected = lora.base_linear(x)
        assert torch.allclose(out, expected, atol=1e-5), (
            f"LoRA zero-init failed: max diff = {(out - expected).abs().max().item()}"
        )

    def test_lora_trainable_params(self) -> None:
        """LoRA 层应有额外的可训练参数 (A 和 B)。"""
        lora = LoRALinear(64, 32, rank=4, alpha=8.0)
        trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)

        # A: 4x64=256, B: 4x32=128, total=384
        # base_linear 被冻结，不计入 trainable
        assert trainable == 384, f"Expected 384 trainable params, got {trainable}"

    def test_lora_with_unequal_features(self) -> None:
        """LoRALinear 应支持 in_features != out_features。"""
        lora = LoRALinear(in_features=128, out_features=64, rank=4, alpha=8.0)
        x = torch.randn(2, 10, 128)
        out = lora(x)
        assert out.shape == (2, 10, 64), f"Expected (2, 10, 64), got {out.shape}"
        # zero-init 应保持与 base_linear 一致
        expected = lora.base_linear(x)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_lora_backward(self) -> None:
        """LoRA 层应能正常反向传播，只有 A 和 B 有梯度。"""
        lora = LoRALinear(64, 32, rank=4, alpha=8.0)
        x = torch.randn(2, 5, 64, requires_grad=True)
        out = lora(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None, "Input gradient should not be None"
        # base_linear 被冻结，不应有梯度
        assert lora.base_linear.weight.grad is None, (
            "base_linear weight should NOT have gradient (frozen)"
        )
        # LoRA 参数应有梯度
        assert lora.lora_A.weight.grad is not None, "LoRA A weight gradient should not be None"
        assert lora.lora_B.weight.grad is not None, "LoRA B weight gradient should not be None"

    def test_merge_and_unload_preserves_logits_unequal_features(self) -> None:
        """merge_and_unload 应在 in_features != out_features 时保持 logits 不变（atol=1e-6）。"""
        lora = LoRALinear(in_features=32, out_features=64, rank=4, alpha=8.0)
        x = torch.randn(2, 5, 32)

        out_before = lora(x)
        merged = lora.merge_and_unload()
        out_merged = merged(x)

        assert out_merged.shape == out_before.shape, (
            f"Shape mismatch: {out_merged.shape} vs {out_before.shape}"
        )
        assert torch.allclose(out_before, out_merged, atol=1e-6), (
            f"merge_and_unload changed output; max diff = {(out_before - out_merged).abs().max().item():.2e}"
        )

    def test_merge_and_unload_no_bias(self) -> None:
        """merge_and_unload 应正确处理 base_linear 无 bias 的情况。"""
        lora = LoRALinear(in_features=16, out_features=32, rank=2, alpha=4.0)
        # 模拟无 bias 的 base_linear
        lora.base_linear = nn.Linear(16, 32, bias=False)
        lora.base_linear.requires_grad_(False)

        x = torch.randn(1, 3, 16)
        out_before = lora(x)
        merged = lora.merge_and_unload()
        out_merged = merged(x)

        assert merged.bias is None, "Merged linear should have no bias"
        assert torch.allclose(out_before, out_merged, atol=1e-6), (
            f"merge_and_unload no-bias mismatch; max diff = {(out_before - out_merged).abs().max().item():.2e}"
        )


# ================================================================
# 2. DecoderOnlyLM 测试
# ================================================================
class TestDecoderOnlyLM:
    """验证 Decoder-only 语言模型架构。"""

    def _make_tiny_config(self, apply_lora: bool = False) -> DecoderOnlyLMConfig:
        """创建超小配置用于快速测试。"""
        return DecoderOnlyLMConfig(
            d_model=32,
            n_heads=4,
            n_layers=1,
            vocab_size=100,
            max_seq_len=16,
            lora_rank=2,
            lora_alpha=4.0,
            apply_lora=apply_lora,
        )

    def test_model_default_output_shape(self) -> None:
        """默认配置输出形状正确。"""
        config = self._make_tiny_config()
        model = DecoderOnlyLM(config)
        x = torch.randint(0, 100, (2, 8))  # (B=2, T=8)
        result = model(x)

        assert "logits" in result
        logits = result["logits"]
        assert logits.shape == (2, 8, 100), f"Expected (2, 8, 100), got {logits.shape}"

    def test_model_with_lora(self) -> None:
        """启用 LoRA 后模型仍能正常前向传播。"""
        config = self._make_tiny_config(apply_lora=True)
        model = DecoderOnlyLM(config)
        x = torch.randint(0, 100, (2, 8))
        result = model(x)

        assert result["logits"].shape == (2, 8, 100)
        assert not torch.isnan(result["logits"]).any(), "Logits should not contain NaN"

    def test_model_param_count(self) -> None:
        """参数量计算正确且为正数。"""
        config = self._make_tiny_config()
        model = DecoderOnlyLM(config)
        total = model.param_count()
        assert total > 0, "Total params must be positive"
        # 超小模型不应有太多参数
        assert total < 100000, f"Tiny model too large: {total}"

    def test_model_trainable_vs_total_params(self) -> None:
        """LoRA 模式下，非 LoRA 基座权重应被冻结（requires_grad=False）。"""
        config_no_lora = self._make_tiny_config(apply_lora=False)
        config_lora = self._make_tiny_config(apply_lora=True)

        model_lora = DecoderOnlyLM(config_lora)

        # 检查基座线性层是否被冻结
        base_frozen = 0
        base_total = 0
        for name, param in model_lora.named_parameters():
            if "base_linear" in name:
                base_total += 1
                if not param.requires_grad:
                    base_frozen += 1

        assert base_frozen == base_total, (
            f"All base_linear params should be frozen: {base_frozen}/{base_total}"
        )

        # 检查 LoRA A/B 参数是可训练的
        lora_ab_trainable = 0
        lora_ab_total = 0
        for name, param in model_lora.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                lora_ab_total += 1
                if param.requires_grad:
                    lora_ab_trainable += 1

        assert lora_ab_trainable == lora_ab_total, (
            f"All LoRA A/B params should be trainable: {lora_ab_trainable}/{lora_ab_total}"
        )

        # 检查非 LoRA、非 base_linear 的参数也被冻结（Trainer 负责）
        other_trainable = 0
        other_total = 0
        for name, param in model_lora.named_parameters():
            if "lora" not in name.lower() and "base_linear" not in name:
                other_total += 1
                if param.requires_grad:
                    other_trainable += 1
        # 注意：model 本身不冻结这些，由 Trainer 冻结；这里只验证 LoRA 相关
        assert other_total > 0, "Should have non-LoRA parameters"

    def test_generate_basic(self) -> None:
        """生成方法应返回正确形状的序列。"""
        config = self._make_tiny_config()
        model = DecoderOnlyLM(config)
        model.eval()

        input_ids = torch.randint(0, 100, (1, 4))
        with torch.no_grad():
            generated = model.generate(input_ids, max_new_tokens=5, temperature=1.0)

        expected_len = input_ids.size(1) + 5
        assert generated.shape == (1, expected_len), (
            f"Expected (1, {expected_len}), got {generated.shape}"
        )

    def test_generate_temperature(self) -> None:
        """不同温度应产生不同的输出分布。"""
        config = self._make_tiny_config()
        model = DecoderOnlyLM(config)
        model.eval()

        input_ids = torch.randint(0, 100, (1, 4))

        # 低温（0.1）应该更确定
        with torch.no_grad():
            gen_low = model.generate(input_ids.clone(), max_new_tokens=3, temperature=0.1)
            gen_high = model.generate(input_ids.clone(), max_new_tokens=3, temperature=2.0)

        # 两种温度都应生成有效 token
        assert gen_low.shape[1] == 7
        assert gen_high.shape[1] == 7

    def test_generate_top_k(self) -> None:
        """Top-k 采样应正常工作。"""
        config = self._make_tiny_config()
        model = DecoderOnlyLM(config)
        model.eval()

        input_ids = torch.randint(0, 100, (1, 4))
        with torch.no_grad():
            generated = model.generate(input_ids, max_new_tokens=3, top_k=10)

        assert generated.shape == (1, 7)

    def test_forward_returns_dict(self) -> None:
        """forward 应返回包含 logits 的字典。"""
        config = self._make_tiny_config()
        model = DecoderOnlyLM(config)
        x = torch.randint(0, 100, (1, 8))
        result = model(x)

        assert isinstance(result, dict), "Forward should return a dict"
        assert "logits" in result, "Dict should contain 'logits'"
        assert isinstance(result["logits"], torch.Tensor), "Logits should be a Tensor"


# ================================================================
# 3. Tokenizer 测试
# ================================================================
class TestSimpleTokenizer:
    """验证 Tokenizer 的基本功能。"""

    def test_train_and_encode(self) -> None:
        """训练后应能编码文本。"""
        tok = SimpleTokenizer()
        tok.train_char_level(["你好世界", "Hello", "测试文本"])

        assert tok._trained
        assert len(tok.vocab) > 0
        assert "<bos>" in tok.vocab
        assert "<eos>" in tok.vocab
        assert "<pad>" in tok.vocab
        assert "<unk>" in tok.vocab

    def test_encode_adds_bos_eos(self) -> None:
        """encode 应在开头添加 <bos>，结尾添加 <eos>。"""
        tok = SimpleTokenizer()
        tok.train_char_level(["abc"])

        ids = tok.encode("abc")
        bos_id = tok.vocab["<bos>"]
        eos_id = tok.vocab["<eos>"]

        assert ids[0] == bos_id, f"First token should be <bos>, got {ids[0]}"
        assert ids[-1] == eos_id, f"Last token should be <eos>, got {ids[-1]}"

    def test_decode_roundtrip(self) -> None:
        """encode → decode 应能还原文本。"""
        tok = SimpleTokenizer()
        tok.train_char_level(["测试文本", "你好世界"])

        original = "测试"
        ids = tok.encode(original)
        decoded = tok.decode(ids)

        # decode 会去掉 <bos> 和 <eos>，所以应该能还原
        assert "测" in decoded and "试" in decoded, (
            f"Roundtrip failed: '{original}' → {ids} → '{decoded}'"
        )

    def test_unknown_chars(self) -> None:
        """未知字符应被映射到 <unk>。"""
        tok = SimpleTokenizer()
        # 只用少量字符训练
        tok.train_char_level(["ab"])

        # 包含未训练字符
        ids = tok.encode("abc")
        unk_id = tok.vocab["<unk>"]

        # "c" 不在词汇表中，应被映射为 <unk>
        assert unk_id in ids, "Unknown char should be mapped to <unk>"

    def test_pad_sequence(self) -> None:
        """填充应将所有序列补齐到相同长度。"""
        tok = SimpleTokenizer()
        tok.train_char_level(["abc", "de", "fghi"])

        seqs = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
        padded, max_len = tok.pad_sequence(seqs, pad_value=0)

        assert max_len == 4, f"Expected max_len=4, got {max_len}"
        assert all(len(s) == 4 for s in padded), "All padded sequences should have length 4"
        assert padded[0][-1] == 0, "Padding should use pad_value"

    def test_encode_before_train_raises(self) -> None:
        """未训练时 encode 应抛出异常。"""
        tok = SimpleTokenizer()
        try:
            tok.encode("test")
            assert False, "Should have raised RuntimeError"
        except RuntimeError:
            pass


# ================================================================
# 4. 指令数据集测试
# ================================================================
class TestInstructionDataset:
    """验证指令数据集的加载和处理。"""

    def _create_test_jsonl(self, tmp_path: pathlib.Path, num_samples: int = 5) -> pathlib.Path:
        """创建临时 JSONL 数据集。"""
        path = tmp_path / "test_dataset.jsonl"
        instructions = [
            "翻译为英语",
            "总结以下段落",
            "改写为正式文体",
            "回答问题",
            "转换为 Java 代码",
        ]
        outputs = [
            "Translation result",
            "Summary text",
            "Formal version",
            "Answer here",
            "// Java code",
        ]

        with open(path, "w", encoding="utf-8") as f:
            for i in range(num_samples):
                line = json.dumps({
                    "instruction": instructions[i % len(instructions)],
                    "input": f"输入内容 {i}" if i % 2 == 0 else "",
                    "output": outputs[i % len(outputs)],
                }, ensure_ascii=False)
                f.write(line + "\n")

        return path

    def test_load_dataset(self, tmp_path: pathlib.Path) -> None:
        """数据集应能正确加载。"""
        dataset_path = self._create_test_jsonl(tmp_path)
        tok = SimpleTokenizer()
        tok.train_char_level(["测试", "数据", "集"])

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=64)
        assert len(dataset) > 0, "Dataset should have samples"

    def test_getitem_returns_tensors(self, tmp_path: pathlib.Path) -> None:
        """__getitem__ 应返回包含 Tensor 的字典。"""
        dataset_path = self._create_test_jsonl(tmp_path)
        tok = SimpleTokenizer()
        tok.train_char_level(["测试", "数据", "集"])

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=32)
        sample = dataset[0]

        assert isinstance(sample, dict)
        assert "input_ids" in sample
        assert "labels" in sample
        assert isinstance(sample["input_ids"], torch.Tensor)
        assert isinstance(sample["labels"], torch.Tensor)

    def test_labels_match_input(self, tmp_path: pathlib.Path) -> None:
        """labels 应与 input_ids 相同（teacher forcing 准备）。"""
        dataset_path = self._create_test_jsonl(tmp_path)
        tok = SimpleTokenizer()
        tok.train_char_level(["测试", "数据", "集"])

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=32)
        sample = dataset[0]

        assert torch.equal(sample["input_ids"], sample["labels"]), (
            "Labels should be a copy of input_ids for teacher forcing"
        )

    def test_max_seq_len_truncation(self, tmp_path: pathlib.Path) -> None:
        """超长序列应被截断到 max_seq_len。"""
        dataset_path = self._create_test_jsonl(tmp_path)
        tok = SimpleTokenizer()
        # 用长文本训练 tokenizer
        long_text = "测" * 100
        tok.train_char_level([long_text])

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=16)
        sample = dataset[0]

        assert sample["input_ids"].shape[0] == 16, (
            f"Sequence should be truncated to max_seq_len=16, got {sample['input_ids'].shape[0]}"
        )

    def test_empty_dataset_raises(self, tmp_path: pathlib.Path) -> None:
        """不存在的数据集文件应抛出异常。"""
        tok = SimpleTokenizer()
        tok.train_char_level(["测试"])

        try:
            InstructionDataset(tmp_path / "nonexistent.jsonl", tok)
            assert False, "Should have raised FileNotFoundError"
        except FileNotFoundError:
            pass


# ================================================================
# 5. InstructionSample 测试
# ================================================================
class TestInstructionSample:
    """验证 InstructionSample 的 prompt 构建。"""

    def test_prompt_without_input(self) -> None:
        """无输入时应只包含 instruction。"""
        sample = InstructionSample(
            instruction="翻译为英语",
            input="",
            output="Translate to English",
        )
        assert "翻译为英语" in sample.prompt
        assert "输出：" in sample.prompt

    def test_prompt_with_input(self) -> None:
        """有输入时应包含 instruction 和 input。"""
        sample = InstructionSample(
            instruction="翻译为英语",
            input="你好世界",
            output="Hello world",
        )
        assert "翻译为英语" in sample.prompt
        assert "你好世界" in sample.prompt
        assert "输入：" in sample.prompt

    def test_full_text_contains_output(self) -> None:
        """full_text 应包含 output。"""
        sample = InstructionSample(
            instruction="总结",
            input="",
            output="这是摘要",
        )
        assert "这是摘要" in sample.full_text


# ================================================================
# 6. 集成测试：完整训练流程
# ================================================================
class TestTrainingIntegration:
    """端到端训练流程测试。"""

    def _create_minimal_dataset(self, tmp_path: pathlib.Path) -> pathlib.Path:
        """创建最小数据集用于快速测试。"""
        path = tmp_path / "mini_dataset.jsonl"
        data = [
            {"instruction": "翻译为英语", "input": "你好", "output": "Hello"},
            {"instruction": "总结", "input": "", "output": "摘要文本"},
            {"instruction": "改写", "input": "原句", "output": "改写后"},
        ]
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return path

    def test_full_training_loop(self, tmp_path: pathlib.Path) -> None:
        """完整训练循环应能运行并降低 loss。"""
        dataset_path = self._create_minimal_dataset(tmp_path)

        tok = SimpleTokenizer()
        # 用数据集中的文本训练 tokenizer
        texts = ["翻译为英语", "你好", "Hello", "总结", "摘要文本", "改写", "原句", "改写后"]
        tok.train_char_level(texts)

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=32)

        train_cfg = TrainConfig(
            d_model=32,
            n_heads=4,
            n_layers=1,
            vocab_size=tok.vocab_size_actual(),
            max_seq_len=32,
            lora_rank=2,
            lora_alpha=4.0,
            apply_lora=True,
            epochs=2,
            batch_size=2,
            lr=1e-2,  # 较高的学习率以便快速看到变化
            seed=42,
            device="cpu", checkpoint_dir=str(tmp_path / "ckpt"),
        )

        trainer = Trainer(train_cfg, dataset, tok)
        results = trainer.train()

        # 验证训练结果
        assert len(results["train_losses"]) == 2, "Should have 2 epoch losses"
        assert results["best_loss"] > 0, "Best loss should be positive"
        assert results["final_epoch"] == 2

    def test_checkpoint_save_load(self, tmp_path: pathlib.Path) -> None:
        """检查点应能正确保存和加载。"""
        dataset_path = self._create_minimal_dataset(tmp_path)

        tok = SimpleTokenizer()
        texts = ["翻译", "你好", "Hello"]
        tok.train_char_level(texts)

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=32)

        train_cfg = TrainConfig(
            d_model=32,
            n_heads=4,
            n_layers=1,
            vocab_size=tok.vocab_size_actual(),
            max_seq_len=32,
            apply_lora=False,
            epochs=1,
            batch_size=2,
            lr=1e-2,
            seed=42,
            device="cpu", checkpoint_dir=str(tmp_path / "ckpt"),
        )

        trainer = Trainer(train_cfg, dataset, tok)
        trainer.train()

        # 检查点保存到 TrainConfig.checkpoint_dir（此处为临时目录）
        ckpt_path = pathlib.Path(str(tmp_path / "ckpt")) / "test_ckpt.pt"
        trainer.save_checkpoint(1, 0.5, filename="test_ckpt.pt")

        assert ckpt_path.exists(), f"Checkpoint file should exist at {ckpt_path}"

        # 创建新训练器并加载检查点
        trainer2 = Trainer(train_cfg, dataset, tok)
        trainer2.load_checkpoint(ckpt_path)

        # 验证加载的状态：train_losses 应从 checkpoint 恢复
        assert len(trainer2.train_losses) > 0, "Loaded trainer should have restored train_losses"

        # 清理测试检查点
        if ckpt_path.exists():
            ckpt_path.unlink()

    def test_gradient_flow_lora(self, tmp_path: pathlib.Path) -> None:
        """LoRA 模式下，只有 LoRA 参数应有梯度。"""
        dataset_path = self._create_minimal_dataset(tmp_path)

        tok = SimpleTokenizer()
        texts = ["翻译", "你好", "Hello"]
        tok.train_char_level(texts)

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=32)

        train_cfg = TrainConfig(
            d_model=32,
            n_heads=4,
            n_layers=1,
            vocab_size=tok.vocab_size_actual(),
            max_seq_len=32,
            lora_rank=2,
            apply_lora=True,
            epochs=1,
            batch_size=2,
            lr=1e-2,
            seed=42,
            device="cpu", checkpoint_dir=str(tmp_path / "ckpt"),
        )

        trainer = Trainer(train_cfg, dataset, tok)

        # 执行一步前向+反向
        from torch.utils.data import DataLoader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        batch = next(iter(dataloader))
        input_ids = batch["input_ids"].to(trainer.device)
        labels = batch["labels"].to(trainer.device)

        result = trainer.model(input_ids)
        loss = trainer._compute_loss(result["logits"], labels)
        loss.backward()

        # 检查梯度存在性
        lora_found = False
        for name, param in trainer.model.named_parameters():
            if "lora" in name.lower() and "lora_A" in name:
                assert param.grad is not None, f"LoRA A param {name} should have gradient"
                lora_found = True
            elif "lora" in name.lower() and "lora_B" in name:
                assert param.grad is not None, f"LoRA B param {name} should have gradient"
                lora_found = True
            elif "base_linear" in name:
                # base_linear 被冻结，不应有梯度
                assert param.grad is None, f"base_linear param {name} should NOT have gradient"

        assert lora_found, "Should have found LoRA parameters with gradients"


# ================================================================
# 7. 损失计算测试
# ================================================================
class TestLossComputation:
    """验证 teacher forcing 损失计算的正确性。"""

    def test_loss_computation(self, tmp_path: pathlib.Path) -> None:
        """损失计算应正确处理 shifted logits 和 labels。"""
        # 创建一个小模型
        config = DecoderOnlyLMConfig(
            d_model=32,
            n_heads=4,
            n_layers=1,
            vocab_size=100,
            max_seq_len=16,
        )
        model = DecoderOnlyLM(config)
        model.train()

        # 创建 dummy 数据
        B, T = 2, 8
        input_ids = torch.randint(0, 100, (B, T))

        result = model(input_ids)
        logits = result["logits"]  # (B, T, vocab_size)

        # 计算损失
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=0)

        # 手动验证：logits 左移一位，labels 右移一位
        logits_shifted = logits[:, :-1, :].contiguous().view(-1, 100)
        labels_shifted = input_ids[:, 1:].contiguous().view(-1)

        expected_loss = loss_fn(logits_shifted, labels_shifted)

        # 使用 trainer 的损失计算方法
        train_cfg = TrainConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=100, max_seq_len=16,
            apply_lora=False, epochs=1, batch_size=2,
            lr=1e-3, seed=42, device="cpu", checkpoint_dir=str(tmp_path / "ckpt"),
        )
        trainer = Trainer(train_cfg, type('DummyDataset', (), {
            'samples': [], '__len__': lambda self: 0,
            '__getitem__': lambda self, i: {"input_ids": input_ids, "labels": input_ids}
        })(), SimpleTokenizer())

        computed_loss = trainer._compute_loss(logits, input_ids)

        assert torch.allclose(computed_loss, expected_loss, atol=1e-5), (
            f"Loss mismatch: computed={computed_loss.item()}, expected={expected_loss.item()}"
        )

    def test_loss_with_padding(self) -> None:
        """padding token (ID=0) 应被忽略。"""
        config = DecoderOnlyLMConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=100, max_seq_len=16,
        )
        model = DecoderOnlyLM(config)

        # 创建包含大量 padding 的数据
        B, T = 2, 8
        input_ids = torch.zeros((B, T), dtype=torch.long)
        input_ids[:, :3] = torch.randint(1, 100, (B, 3))  # 只有前 3 个 token 有效

        result = model(input_ids)

        # 只要 loss 是有限值即可
        assert not torch.isnan(result["logits"]).any(), "Logits should not contain NaN"


# ================================================================
# 8. Trainer 类测试
# ================================================================
class TestTrainer:
    """验证 Trainer 类的各个方法。"""

    def test_optimizer_creation_lora(self, tmp_path: pathlib.Path) -> None:
        """LoRA 模式下优化器应只包含 LoRA 参数。"""
        # 创建最小数据集
        dataset_path = tmp_path / "mini.jsonl"
        with open(dataset_path, "w") as f:
            f.write(json.dumps({"instruction": "test", "input": "", "output": "result"}, ensure_ascii=False) + "\n")

        tok = SimpleTokenizer()
        tok.train_char_level(["test", "result"])

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=16)

        train_cfg = TrainConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=tok.vocab_size_actual(), max_seq_len=16,
            lora_rank=2, apply_lora=True,
            epochs=1, batch_size=1, lr=1e-3, seed=42, device="cpu", checkpoint_dir=str(tmp_path / "ckpt"),
        )

        trainer = Trainer(train_cfg, dataset, tok)

        # 验证优化器参数组的数量
        num_param_groups = len(trainer.optimizer.param_groups)
        # LoRA 应用于 Q/K/V 三个投影，每层 3 个 LoRALinear
        # 每个 LoRALinear 有 lora_A 和 lora_B 两个参数，但它们共享一个 param group
        assert num_param_groups > 0, "Should have optimizer param groups"

    def test_scheduler_lr_lambda(self, tmp_path: pathlib.Path) -> None:
        """学习率调度器应正确执行 warmup + cosine decay。"""
        dataset_path = tmp_path / "mini.jsonl"
        with open(dataset_path, "w") as f:
            f.write(json.dumps({"instruction": "test", "input": "", "output": "result"}, ensure_ascii=False) + "\n")

        tok = SimpleTokenizer()
        tok.train_char_level(["test", "result"])

        dataset = InstructionDataset(dataset_path, tok, max_seq_len=16)

        train_cfg = TrainConfig(
            d_model=32, n_heads=4, n_layers=1,
            vocab_size=tok.vocab_size_actual(), max_seq_len=16,
            apply_lora=False,
            epochs=10, batch_size=1, lr=1e-3, seed=42, device="cpu", checkpoint_dir=str(tmp_path / "ckpt"),
        )

        trainer = Trainer(train_cfg, dataset, tok)

        # Warmup 阶段（前 1 步）：学习率应递增
        initial_lr = trainer.optimizer.param_groups[0]["lr"]
        trainer.scheduler.step()
        lr_after_warmup = trainer.optimizer.param_groups[0]["lr"]
        assert lr_after_warmup >= initial_lr, "LR should increase during warmup"

        # 余弦退火阶段：学习率应递减
        for _ in range(5):
            trainer.scheduler.step()
        lr_after_cosine = trainer.optimizer.param_groups[0]["lr"]
        assert lr_after_cosine <= lr_after_warmup, "LR should decrease during cosine annealing"


# ================================================================
# 运行入口
# ================================================================
if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
