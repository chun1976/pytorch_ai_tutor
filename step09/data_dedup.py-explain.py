#!/usr/bin/env python3
"""
Step 09：数据去重（教学注释版）
===============================
提供多种去重策略：
- 精确去重（exact match）
- 模糊去重（SimHash + 汉明距离）
- 近似重复检测（minHash + LSH）

用法：
    python step09/data_dedup.py [--corpus data/corpus.txt] [--method exact|simhash|minhash]
"""
import re
from collections import Counter
from pathlib import Path


class ExactDeduplicator:
    """精确去重。"""

    def __init__(self):
        self.seen = set()
        self.unique_count = 0
        self.duplicate_count = 0

    def process(self, texts):
        """处理文本列表，返回唯一文本。"""
        unique = []
        for i, text in enumerate(texts):
            normalized = self._normalize(text)
            if normalized not in self.seen:
                self.seen.add(normalized)
                unique.append(text)
                self.unique_count += 1
            else:
                self.duplicate_count += 1
        return unique

    @staticmethod
    def _normalize(text):
        '''
        1. 文本规范化
           在进行精确匹配之前，需要先规范化文本：
           - 转小写：避免 "Hello" 和 "hello" 被视为不同
           - 去除多余空白：合并连续空格为单个空格
        '''
        return ' '.join(text.lower().split())


class SimHashDeduplicator:
    '''
    2. SimHash — 局部敏感哈希
       SimHash 将高维文本映射为一个固定长度的哈希值（如 64 位）。
       相似的文本会产生相似的哈希值（汉明距离小）。
       
       应用场景：
       - 网页去重（Google 使用）
       - 新闻文章去重
       - 重复评论检测
       
       优点：
       - 速度快：O(n * d) 其中 n 是文本数，d 是哈希位数
       - 内存占用小：只需存储哈希值
       - 支持分布式计算
       
       缺点：
       - 需要选择合适阈值
       - 对短文本效果较差
    '''

    def __init__(self, threshold=3):
        self.threshold = threshold  # 汉明距离阈值

    def _hash_bytes(self, b):
        """简单 hash 函数。"""
        import hashlib
        return int(hashlib.md5(b).hexdigest(), 16)

    def _get_bits(self, h, n=64):
        """将 hash 值转为二进制位向量。"""
        return [(h >> i) & 1 for i in range(n)]

    def _simhash(self, text, n=64):
        '''
        3. SimHash 计算步骤
           1. 分词：将文本分割为单词
           2. Hash：对每个单词计算 MD5 hash
           3. 位向量：将 hash 转为 64 位二进制向量
           4. 加权求和：每个词的位向量乘以其频率，累加
           5. 符号：正数为 1，负数为 0
        '''
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return 0
        hash_vec = [0] * n
        for word in words:
            h = self._hash_bytes(word.encode('utf-8'))
            bits = self._get_bits(h, n)
            for i in range(n):
                hash_vec[i] += (2 * bits[i] - 1)

        sim = 0
        for i, v in enumerate(hash_vec):
            if v > 0:
                sim |= (1 << i)
        return sim

    @staticmethod
    def _hamming_distance(h1, h2, n=64):
        '''
        4. 汉明距离
           汉明距离是两个等长字符串在不同位置上的字符个数。
           对于二进制哈希值，可以用 XOR 然后数 1 的个数。
           
           例如：h1=1101, h2=1001 -> XOR=0100 -> 距离=1
        '''
        xor = h1 ^ h2
        return bin(xor).count('1')

    def process(self, texts):
        """处理文本列表，返回唯一文本。"""
        unique = []
        for text in texts:
            sim = self._simhash(text)
            is_dup = False
            for seen_sim, _ in self.seen:
                if self._hamming_distance(sim, seen_sim) <= self.threshold:
                    self.duplicate_count += 1
                    is_dup = True
                    break
            if not is_dup:
                self.seen.append((sim, text))
                unique.append(text)
                self.unique_count += 1
        return unique


class MinHashDeduplicator:
    '''
    5. MinHash — 近似重复检测
       MinHash 是另一种局部敏感哈希方法，用于估计 Jaccard 相似度。
       
       Jaccard 相似度：
       J(A, B) = |A ∩ B| / |A ∪ B|
       
       MinHash 的核心思想：
       - 对集合 A 和 B 应用多个随机哈希函数
       - 记录每个哈希函数的最小值（min-hash）
       - 两个集合的 min-hash 值相同的概率 = Jaccard 相似度
       
       应用场景：
       - 文档近似重复检测
       - 推荐系统中的相似物品发现
       - 代码重复检测
    '''

    def __init__(self, num_hashes: int = 100, threshold: float = 0.8) -> None:
        self.num_hashes = num_hashes
        self.threshold = threshold
        self.seen_signatures: list[list[int]] = []
        self.unique_count = 0
        self.duplicate_count = 0

    @staticmethod
    def _tokenize(text: str, ngram_size: int = 5) -> list[str]:
        """N-gram 分词。"""
        text = text.lower().strip()
        if len(text) < ngram_size:
            return [text]
        return [text[i:i + ngram_size] for i in range(len(text) - ngram_size + 1)]

    def _minhash_signature(
        self, tokens: list[str], seed: int = 42
    ) -> list[int]:
        '''
        6. MinHash 签名计算
           对每个 token 计算多个哈希值，取最小的作为签名。
           签名向量长度 = num_hashes（默认 100）
        '''
        import hashlib

        signature: list[int] = [2**64 - 1] * self.num_hashes
        for token in tokens:
            h = int(hashlib.md5(f"{seed}:{token}".encode()).hexdigest(), 16)
            for i in range(self.num_hashes):
                hash_val = int(
                    hashlib.sha256(f"{i}:{seed}:{token}".encode()).hexdigest(), 16
                )
                signature[i] = min(signature[i], hash_val)
        return signature

    def _jaccard_similarity(
        self, sig1: list[int], sig2: list[int]
    ) -> float:
        '''
        7. Jaccard 相似度估计
           两个签名向量相同位置元素的比例 = Jaccard 相似度的无偏估计。
           签名向量越长，估计越准确。
        '''
        matching = sum(1 for a, b in zip(sig1, sig2) if a == b)
        return matching / len(sig1)

    def process(self, texts: list[str]) -> list[str]:
        """处理文本列表，返回唯一文本。"""
        unique = []

        for text in texts:
            tokens = self._tokenize(text)
            sig = self._minhash_signature(tokens)

            is_dup = False
            for seen_sig in self.seen_signatures:
                if not seen_sig:
                    continue
                sim = self._jaccard_similarity(sig, seen_sig)
                if sim >= self.threshold:
                    self.duplicate_count += 1
                    is_dup = True
                    break

            if not is_dup:
                self.seen_signatures.append(sig)
                unique.append(text)
                self.unique_count += 1

        return unique


def main():
    import argparse
    parser = argparse.ArgumentParser(description="数据去重工具")
    parser.add_argument("--corpus", type=str, default="test_corpus_repeated.txt", help="语料文件")
    parser.add_argument("--method", choices=["exact", "simhash", "minhash"], default="exact", help="去重方法")
    parser.add_argument("--threshold", type=int, default=3, help="SimHash 汉明距离阈值")
    parser.add_argument("--hashes", type=int, default=50, help="MinHash 哈希函数数量")
    args = parser.parse_args()

    corpus_path = Path("data") / args.corpus if not Path(args.corpus).is_absolute() else Path(args.corpus)
    if not corpus_path.exists():
        corpus_path = Path(args.corpus)

    texts = [line.strip() for line in open(corpus_path, 'r', encoding='utf-8') if line.strip()]
    print(f"原始文本: {len(texts)} 条")

    freq = Counter(t.strip() for t in texts)
    duplicates = sum(v - 1 for v in freq.values() if v > 1)
    print(f"精确重复: {duplicates} 条")

    if args.method == "exact":
        dedup = ExactDeduplicator()
    elif args.method == "simhash":
        dedup = SimHashDeduplicator(threshold=args.threshold)
    else:
        dedup = MinHashDeduplicator(num_hashes=args.hashes, threshold=0.8)

    unique_texts = dedup.process(texts)

    print(f"\n去重结果: {len(unique_texts)} 条（保留 {dedup.unique_count}, "
          f"移除 {dedup.duplicate_count}）")
    print(f"去重率: {dedup.duplicate_count / (dedup.unique_count + dedup.duplicate_count) * 100:.1f}%")

    output_path = Path("data") / "corpus_deduped.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for text in unique_texts:
            f.write(text + '\n')
    print(f"\n去重结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
