#!/usr/bin/env python3
"""
Step 09：训练自定义 Tokenizer（教学注释版）
============================================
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
        '''
        1. 字符级分词
           最简单的方式：将每个字符作为一个 token。
           词汇表 = 所有出现过的字符 + 特殊 token。
           
           优点：
           - 词汇表小（中文约 3000-5000 字符）
           - 不会遇到未登录词（OOV）问题
           
           缺点：
           - 序列很长（"hello" = ["h","e","l","l","o"]，5 个 token）
           - 无法捕捉子词语义（"un" + "happy" 的关系）
        '''
        chars = set()
        for text in texts:
            chars.update(text)
        chars.update(self.special_tokens)
        self.vocab = {ch: i for i, ch in enumerate(sorted(chars))}
        print(f"字符级 Tokenizer: 词汇表大小 = {len(self.vocab)}")

    def train_bpe(self, texts, vocab_size=None):
        '''
        2. BPE（Byte-Pair Encoding）算法
           BPE 是一种子词分词算法，由 Gage (1994) 提出，
           后被 Google 用于神经机器翻译，现在被 GPT-2、GPT-3、BERT 等广泛使用。
           
           算法步骤：
           a) 统计所有词频
           b) 初始词汇表 = 所有字符 + 特殊 token
           c) 迭代：
              - 统计所有相邻字符对（bigram）的频率
              - 找到频率最高的 bigram
              - 将最高频 bigram 合并为新 token
              - 更新词汇表
           d) 重复 c 直到词汇表达到目标大小
           
           例如：
           初始词汇表: {h,e,l,o,r,s,t,u,n,i,...}
           高频 bigram: "th"(500), "he"(450), "in"(400)...
           合并 "th" -> 词汇表加入 "th"
           重复...
           最终词汇表: {h,e,l,o,r,s,t,u,n,i,..., "th", "in", "tion", ...}
           
           优势：
           - 平衡词汇表大小和序列长度
           - 可以表示任何单词（即使不在词汇表中）
           - 捕捉词缀信息（"un" + "happy"）
        '''
        if vocab_size is None:
            vocab_size = self.vocab_size

        for text in texts:
            words = re.findall(r'\b\w+\b', text.lower())
            self.word_freq.update(words)

        char_vocab = set()
        for word in self.word_freq:
            char_vocab.update(word)
        char_vocab.update(self.special_tokens)

        symbols = {}
        for i, ch in enumerate(char_vocab):
            symbols[ch] = i

        merge_counts = Counter()
        for word, freq in self.word_freq.items():
            chars = list(word)
            for i in range(len(chars) - 1):
                bigram = tuple(chars[i:i+2])
                merge_counts[bigram] += freq

        for _ in range(vocab_size - len(symbols)):
            if not merge_counts:
                break
            best_pair, count = merge_counts.most_common(1)[0]
            new_symbol = ''.join(best_pair)
            symbols[new_symbol] = len(symbols)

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
        '''
        3. 编码（文本 -> token IDs）
           将文本转换为 token ID 序列。
           使用贪心最长匹配：优先匹配长的 token。
        '''
        if len(self.vocab) <= len(self.special_tokens):
            return [self.vocab.get(ch, self.vocab["<unk>"]) for ch in text]
        else:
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
        '''
        4. 解码（token IDs -> 文本）
           将 token ID 序列还原为文本。
           注意：BPE 解码可能不完全可逆（因为合并操作丢失了分隔信息）。
        '''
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

    tokenizer = SimpleTokenizer(vocab_size=args.vocab_size)
    if args.mode == "char":
        tokenizer.train_char_level(texts)
    else:
        tokenizer.train_bpe(texts, args.vocab_size)

    test_text = "Attention is all you need"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"\n测试:")
    print(f"  原文: {test_text}")
    print(f"  编码: {encoded}")
    print(f"  解码: {decoded}")

    tokenizer.save(args.output)


if __name__ == "__main__":
    main()
