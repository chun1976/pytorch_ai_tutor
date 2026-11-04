#!/usr/bin/env python3
"""lm_data.py — Character-level tokenizer and dataset utilities for LM scaling experiments.

纯 Python + PyTorch 实现，不依赖 datasets/huggingface 库（datasets 仅用于尝试下载）。
核心组件：
- CharTokenizer: 字符级分词器，支持 encode/decode/save/load
- load_corpus: 加载语料文本（优先尝试 HF datasets，失败则回退到本地文件）
- build_lm_datasets: 将文本切分为训练/验证 token 张量
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

_STEP10_DIR = Path(__file__).parent
_PROJECT_DIR = _STEP10_DIR.parent
_FALLBACK_MIN_CHARS = 3_000_000

_SPECIAL_TOKENS = ("<bos>", "<eos>", "<pad>", "<unk>")


class CharTokenizer:
    """字符级分词器。

    词汇表由语料中所有出现过的字符排序后组成，并附加 4 个特殊 token：
    <bos>, <eos>, <pad>, <unk>。
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.id_to_char: list[str] = []
        self._vocab_size: int = 0

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def build(self, text: str) -> None:
        """从文本构建词汇表（排序字符 + 特殊 token）。"""
        chars = sorted(set(text))
        special_map = {s: i for i, s in enumerate(_SPECIAL_TOKENS)}
        # 特殊 token 放在前面（索引 0..3），正常字符从索引 4 开始
        self.vocab = dict(special_map)
        for c in chars:
            if c not in self.vocab:
                self.vocab[c] = len(self.vocab)
        self.id_to_char = [ch for ch, _ in sorted(self.vocab.items(), key=lambda x: x[1])]
        self._vocab_size = len(self.vocab)

    def encode(self, text: str, add_bos_eos: bool = True) -> list[int]:
        """将文本编码为 token ID 列表。"""
        unk_id = self.vocab.get("<unk>")
        ids = [self.vocab.get(c, unk_id) for c in text]
        if add_bos_eos:
            bos_id = self.vocab.get("<bos>")
            eos_id = self.vocab.get("<eos>")
            prefix = [bos_id] if bos_id is not None else []
            suffix = [eos_id] if eos_id is not None else []
            ids = prefix + ids + suffix
        return ids

    def decode(self, ids: list[int], strip_bos_eos: bool = True) -> str:
        """将 token ID 列表解码为文本。"""
        bos_id = self.vocab.get("<bos>")
        eos_id = self.vocab.get("<eos>")
        if strip_bos_eos and ids and ids[0] == bos_id:
            ids = ids[1:]
        if ids and eos_id is not None and ids[-1] == eos_id:
            ids = ids[:-1]
        return "".join(self.id_to_char[i] if i < len(self.id_to_char) else "<unk>" for i in ids)

    def save(self, path: Path) -> None:
        """保存 tokenizer 到 JSON 文件。"""
        data = {
            "vocab": self.vocab,
            "id_to_char": self.id_to_char,
            "vocab_size": self._vocab_size,
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        """从 JSON 文件加载 tokenizer。"""
        tok = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        tok.vocab = data["vocab"]
        tok.id_to_char = data["id_to_char"]
        tok._vocab_size = data["vocab_size"]
        return tok


def load_corpus(use_hf: bool = False) -> str:
    """加载语料文本。

    默认**不联网**，直接使用本地语料（保证离线可复现）：
    1. step09/some_real_text.txt
    2. step11/data/alpaca_style.jsonl
    3. 内置中英文段落
    重复拼接直到至少 _FALLBACK_MIN_CHARS 字符。

    设置 ``use_hf=True``（或 CLI ``--hf-data``）时才尝试下载 wikitext-2。
    """
    if use_hf:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            text = "\n".join(str(x) for x in ds["text"])
            if len(text) >= 10_000:
                print(f"[lm_data] Loaded wikitext via datasets: {len(text):,} chars")
                return text
        except Exception as e:  # noqa: BLE001 - optional dependency / offline
            print(f"[lm_data] datasets load failed: {e}")

    # 回退方案（默认路径）
    print("[lm_data] Falling back to local text sources...")
    parts: list[str] = []

    # 1. step09/some_real_text.txt
    src1 = _PROJECT_DIR / "step09" / "some_real_text.txt"
    if src1.exists():
        parts.append(src1.read_text(encoding="utf-8"))
    else:
        print(f"[lm_data] Warning: {src1} not found")

    # 2. step11/data/alpaca_style.jsonl — 提取 instruction + output
    src2 = _PROJECT_DIR / "step11" / "data" / "alpaca_style.jsonl"
    if src2.exists():
        lines = src2.read_text(encoding="utf-8").strip().split("\n")
        texts = []
        for line in lines:
            try:
                obj = json.loads(line)
                texts.append(f"{obj.get('instruction', '')} {obj.get('output', '')}")
            except json.JSONDecodeError:
                pass
        parts.append("\n".join(texts))
    else:
        print(f"[lm_data] Warning: {src2} not found")

    # 3. 内置中英文段落
    built_in = (
        "The quick brown fox jumps over the lazy dog. "
        "Machine learning is a subset of artificial intelligence. "
        "Deep learning uses neural networks with many layers. "
        "Transformers have become the dominant architecture for language models. "
        "Attention is all you need. "
        "自回归语言模型通过预测下一个词来生成文本。"
        "大语言模型（LLM）在自然语言处理任务上取得了显著成果。"
        "Transformer 架构基于自注意力机制，能够并行计算。"
        "缩放定律（Scaling Laws）描述了模型性能与计算量、数据量之间的关系。"
        "Chinchilla 论文指出模型和数据应该以相同速率增长以实现最优效率。"
        "梯度下降是训练神经网络的核心优化算法。"
        "反向传播通过链式法则高效计算梯度。"
        "Layer Normalization 有助于训练深层网络。"
        "Token 级别的交叉熵损失是语言模型的标准训练目标。"
        "预训练 + 微调是迁移学习的经典范式。"
        "Prompt engineering 可以显著提升零样本和少样本学习能力。"
        "LoRA 通过低秩分解实现高效的参数微调。"
        "思维链（Chain-of-Thought）提示能够激发模型的推理能力。"
        "Reinforcement Learning from Human Feedback（RLHF）用于对齐大模型行为。"
        "GPT-4 和 Claude 是当前最先进的大语言模型代表。"
        "多模态模型能够同时处理文本、图像和音频等多种输入。"
    )
    parts.append(built_in)

    text = "\n".join(parts)
    original_len = len(text)

    # 重复拼接直到达到最小字符数
    round_num = 1
    while len(text) < _FALLBACK_MIN_CHARS:
        text += "\n" + text
        round_num += 1

    print(
        f"[lm_data] Fallback corpus: {original_len:,} → {len(text):,} chars "
        f"({round_num} rounds, repeated to reach {_FALLBACK_MIN_CHARS:,})"
    )
    return text


def build_lm_datasets(
    text: str,
    tokenizer: CharTokenizer,
    seq_len: int = 128,
    val_ratio: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """将文本切分为训练/验证 token 张量。

    使用简单连续块切分（contiguous chunking）：将 token 序列按 seq_len 分段，
    前 val_ratio 部分作为验证集，其余作为训练集。

    Args:
        text: 原始文本
        tokenizer: 已构建的 CharTokenizer
        seq_len: 每个训练样本的序列长度
        val_ratio: 验证集比例

    Returns:
        train_tokens: (num_train_chunks, seq_len) 训练 token 张量
        val_tokens: (num_val_chunks, seq_len) 验证 token 张量
    """
    ids = tokenizer.encode(text, add_bos_eos=False)
    total = len(ids)
    val_size = int(total * val_ratio)
    train_size = total - val_size

    # 截断到 seq_len 的整数倍
    train_tokens_flat = ids[:train_size]
    val_tokens_flat = ids[train_size:total]

    # Align to seq_len multiples
    train_chunks = (len(train_tokens_flat) // seq_len) * seq_len
    val_chunks = (len(val_tokens_flat) // seq_len) * seq_len

    # Use torch.as_tensor to avoid issues with list-to-tensor conversion
    train_arr = train_tokens_flat[:train_chunks]
    val_arr = val_tokens_flat[:val_chunks]
    train_tensor = torch.as_tensor(
        train_arr, dtype=torch.int64
    ).reshape(-1, seq_len)
    val_tensor = torch.as_tensor(
        val_arr, dtype=torch.int64
    ).reshape(-1, seq_len)

    print(
        f"[lm_data] Built datasets: train={train_tensor.shape[0]:,} chunks, "
        f"val={val_tensor.shape[0]:,} chunks, seq_len={seq_len}"
    )
    return train_tensor, val_tensor


if __name__ == "__main__":
    # 快速自检
    tok = CharTokenizer()
    corpus = load_corpus()
    tok.build(corpus)
    print(f"Vocab size: {tok.vocab_size}")
    train, val = build_lm_datasets(corpus, tok, seq_len=64)
    print(f"Train shape: {train.shape}, Val shape: {val.shape}")
    # 测试 round-trip
    sample = train[0].tolist()
    decoded = tok.decode(sample)
    print(f"Sample decode (first 100 chars): {decoded[:100]!r}")
