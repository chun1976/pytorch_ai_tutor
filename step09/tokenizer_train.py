#!/usr/bin/env python3
"""
Step 09：训练自定义 Tokenizer
==============================
使用 Byte-Pair Encoding (BPE) 算法从文本语料训练 tokenizer。
支持：
- 字符级分词（char-level）
- BPE 分词
- 词汇表保存/加载
- 文本编码/解码

用法：
    python step09/tokenizer_train.py [--vocab-size 5000] [--corpus data/corpus.txt]
"""
import os
import re
import json
import argparse
from collections import Counter
from pathlib import Path


class SimpleTokenizer:
    """简易 BPE Tokenizer。"""

    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.word_freq = Counter()
        self.vocab = {}
        self.special_tokens = ["<unk>", "<pad>", "<bos>", "<eos>"]

    def train_char_level(self, texts):
        """字符级训练。"""
        chars = set()
        for text in texts:
            chars.update(text)
        # 添加特殊 token
        chars.update(self.special_tokens)
        # 构建词汇表
        self.vocab = {ch: i for i, ch in enumerate(sorted(chars))}
        print(f"字符级 Tokenizer: 词汇表大小 = {len(self.vocab)}")

    def train_bpe(self, texts, vocab_size=None):
        """BPE 训练。"""
        if vocab_size is None:
            vocab_size = self.vocab_size

        # 统计词频
        for text in texts:
            words = re.findall(r'\b\w+\b', text.lower())
            self.word_freq.update(words)

        # 初始字符词汇表
        char_vocab = set()
        for word in self.word_freq:
            char_vocab.update(word)
        char_vocab.update(self.special_tokens)

        # BPE 合并
        symbols = {}
        for i, ch in enumerate(char_vocab):
            symbols[ch] = i

        merge_counts = Counter()
        for word, freq in self.word_freq.items():
            chars = list(word)
            for i in range(len(chars) - 1):
                bigram = tuple(chars[i:i+2])
                merge_counts[bigram] += freq

        # 迭代合并
        for _ in range(vocab_size - len(symbols)):
            if not merge_counts:
                break
            best_pair, count = merge_counts.most_common(1)[0]
            new_symbol = ''.join(best_pair)
            symbols[new_symbol] = len(symbols)

            # 更新词频
            new_merge_counts = Counter()
            for word, freq in self.word_freq.items():
                chars = list(word)
                i = 0
                while i < len(chars) - 1:
                    bigram = tuple(chars[i:i+2])
                    if bigram == best_pair:
                        chars[i] = new_symbol
                        chars.pop(i+1)
                    i += 1
                for j in range(len(chars) - 1):
                    new_merge_counts[tuple(chars[j:j+2])] += freq
            merge_counts = new_merge_counts

        self.vocab = symbols
        print(f"BPE Tokenizer: 词汇表大小 = {len(self.vocab)}")

    def encode(self, text):
        """编码文本为 token IDs。"""
        if len(self.vocab) <= len(self.special_tokens):
            # 字符级编码
            return [self.vocab.get(ch, self.vocab["<unk>"]) for ch in text]
        else:
            # BPE 编码
            words = re.findall(r'\b\w+\b', text.lower())
            tokens = []
            for word in words:
                chars = list(word)
                i = 0
                while i < len(chars) - 1:
                    bigram = tuple(chars[i:i+2])
                    if bigram in self.vocab:
                        chars[i] = ''.join(bigram)
                        chars.pop(i+1)
                    else:
                        i += 1
                tokens.extend(self.vocab.get(c, self.vocab["<unk>"]) for c in chars)
            return tokens

    def decode(self, token_ids):
        """解码 token IDs 为文本。"""
        reverse_vocab = {v: k for k, v in self.vocab.items()}
        return ''.join(reverse_vocab.get(tid, '?') for tid in token_ids)

    def save(self, path):
        """保存 tokenizer 到文件。"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab_size': self.vocab_size,
                'vocab': self.vocab,
                'special_tokens': self.special_tokens,
            }, f, indent=2, ensure_ascii=False)
        print(f"Tokenizer 已保存到: {path}")

    @classmethod
    def load(cls, path):
        """从文件加载 tokenizer。"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tok = cls(vocab_size=data['vocab_size'])
        tok.vocab = data['vocab']
        tok.special_tokens = data['special_tokens']
        print(f"Tokenizer 已从 {path} 加载")
        return tok


def main():
    parser = argparse.ArgumentParser(description="训练自定义 Tokenizer")
    parser.add_argument("--vocab-size", type=int, default=5000, help="词汇表大小")
    parser.add_argument("--corpus", type=str, default=None, help="语料文件路径")
    parser.add_argument("--output", type=str, default="data/tokenizer.json", help="输出路径")
    parser.add_argument("--mode", choices=["char", "bpe"], default="bpe", help="训练模式")
    args = parser.parse_args()

    # 准备语料
    if args.corpus and os.path.exists(args.corpus):
        with open(args.corpus, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
    else:
        texts = [
            "The quick brown fox jumps over the lazy dog",
            "Machine learning is a subset of artificial intelligence",
            "Neural networks are inspired by biological neurons",
            "Deep learning has revolutionized computer vision and natural language processing",
            "Transformers have become the dominant architecture for language models",
            "Attention mechanisms allow models to focus on relevant parts of input",
        ]

    # 训练
    tokenizer = SimpleTokenizer(vocab_size=args.vocab_size)
    if args.mode == "char":
        tokenizer.train_char_level(texts)
    else:
        tokenizer.train_bpe(texts, args.vocab_size)

    # 测试
    test_text = "Attention is all you need"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"\n测试:")
    print(f"  原文: {test_text}")
    print(f"  编码: {encoded}")
    print(f"  解码: {decoded}")

    # 保存
    tokenizer.save(args.output)


if __name__ == "__main__":
    main()
