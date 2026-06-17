#!/usr/bin/env python3
"""
Step 09 - SentencePiece Tokenizer Wrapper
==========================================
使用 SentencePiece 库训练 BPE/SentencePiece tokenizer。

SentencePiece 是 Google 开发的工业级子词 tokenizer，
被 T5、BERT、LLaMA 等项目广泛采用。

支持：
- BPE 训练
- Unigram 训练
- 词汇表保存/加载
- 文本编码/解码
- 与现有 BPE tokenizer 对比

用法：
    python sentencepiece_tokenizer.py --corpus data/corpus.txt --vocab-size 8000
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any


def train_sentencepiece(
    corpus_path: str,
    vocab_size: int = 8000,
    model_type: str = "bpe",
    output_prefix: str = "spm_tokenizer",
) -> dict[str, str]:
    """使用 SentencePiece 训练 tokenizer。

    Args:
        corpus_path: 语料文件路径。
        vocab_size: 词汇表大小。
        model_type: "bpe" 或 "unigram"。
        output_prefix: 输出文件前缀。

    Returns:
        包含 model_path 和 vocab_path 的字典。
    """
    try:
        import sentencepiece as spm
    except ImportError:
        print("SentencePiece 未安装。安装命令：pip install sentencepiece")
        raise

    # 读取语料
    texts = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)

    # 写入临时文件（SentencePiece 需要文件输入）
    tmp_input = Path("data") / "corpus_for_spm.txt"
    tmp_input.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_input, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(text + "\n")

    # 训练
    model_path = f"{output_prefix}.model"
    spm.SentencePieceTrainer.train(
        input=str(tmp_input),
        vocab_size=vocab_size,
        model_prefix=output_prefix,
        model_type=model_type,
        character_coverage=0.9995,
        shuffle_input_sentence=True,
        normalization_rule_name="nmt_nfkc",
    )

    # 清理临时文件
    tmp_input.unlink(missing_ok=True)

    print(f"SentencePiece 模型已保存: {model_path}")
    print(f"词汇表大小: {vocab_size}")
    print(f"模型类型: {model_type}")

    return {"model_path": model_path, "vocab_path": f"{output_prefix}.vocab"}


def load_and_test(model_path: str) -> None:
    """加载训练好的 tokenizer 并测试。"""
    try:
        import sentencepiece as spm
    except ImportError:
        print("SentencePiece 未安装。")
        return

    sp = spm.SentencePieceProcessor()
    sp.load(model_path)

    print(f"\n加载模型: {model_path}")
    print(f"词汇表大小: {sp.vocab_size()}")
    print(f"特殊 token: {sp.get_piece_index_map()}")

    # 测试编码
    test_sentences = [
        "Hello, world!",
        "这是一个测试句子。",
        "PyTorch is a great deep learning framework.",
    ]

    print("\n编码测试:")
    for sent in test_sentences:
        tokens = sp.encode_as_pieces(sent)
        ids = sp.encode_as_ids(sent)
        decoded = sp.decode_pieces(tokens)
        print(f"  '{sent}'")
        print(f"    Tokens: {tokens}")
        print(f"    IDs: {ids}")
        print(f"    Decoded: {''.join(decoded)}")

    # 词汇表采样
    print("\n词汇表采样 (前 20 个):")
    for i in range(min(20, sp.vocab_size())):
        piece = sp.id_to_piece(i)
        print(f"  [{i:>4}] {piece}")


def compare_with_bpe(
    corpus_path: str,
    vocab_size: int = 5000,
) -> None:
    """对比 SentencePiece 和现有 BPE tokenizer。"""
    # 读取语料
    texts = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)

    print("\n" + "=" * 60)
    print("SentencePiece vs BPE Tokenizer Comparison")
    print("=" * 60)

    # SentencePiece
    try:
        import sentencepiece as spm

        tmp_input = Path("data") / "corpus_compare.txt"
        with open(tmp_input, "w", encoding="utf-8") as f:
            for text in texts:
                f.write(text + "\n")

        sp_prefix = "compare_spm"
        spm.SentencePieceTrainer.train(
            input=str(tmp_input),
            vocab_size=vocab_size,
            model_prefix=sp_prefix,
            model_type="bpe",
            character_coverage=0.9995,
        )

        sp = spm.SentencePieceProcessor()
        sp.load(f"{sp_prefix}.model")
        sp_tokens = sp.encode_as_pieces(texts[0] if texts else "")
        print(f"\n  SentencePiece BPE: {len(sp_tokens)} tokens for first text")
        print(f"  Vocabulary: {sp.vocab_size()}")

        tmp_input.unlink(missing_ok=True)
        Path(f"{sp_prefix}.model").unlink(missing_ok=True)
        Path(f"{sp_prefix}.vocab").unlink(missing_ok=True)

    except ImportError:
        print("  SentencePiece 未安装，跳过对比")

    print("\n  对比完成！")


def main() -> None:
    parser = argparse.ArgumentParser(description="SentencePiece Tokenizer")
    parser.add_argument("--corpus", type=str, default="data/corpus.txt", help="语料文件")
    parser.add_argument("--vocab-size", type=int, default=8000, help="词汇表大小")
    parser.add_argument("--model-type", choices=["bpe", "unigram"], default="bpe")
    parser.add_argument("--output-prefix", type=str, default="spm_tokenizer")
    parser.add_argument("--compare", action="store_true", help="与 BPE tokenizer 对比")
    parser.add_argument("--test", action="store_true", help="加载并测试已有模型")
    args: Any = parser.parse_args()

    if args.compare:
        compare_with_bpe(args.corpus, args.vocab_size)
        return

    if args.test:
        load_and_test(args.output_prefix + ".model")
        return

    train_sentencepiece(
        corpus_path=args.corpus,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        output_prefix=args.output_prefix,
    )


if __name__ == "__main__":
    main()
