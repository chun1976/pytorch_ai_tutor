#!/usr/bin/env python3
"""
Step 09：数据混合训练（Data Mixture）
======================================
从多个来源混合训练数据，支持：
- 多源权重混合
- 分层采样（按领域/语言）
- 数据比例调节

用法：
    python step09/data_mixture.py
"""
import random
from collections import defaultdict
from pathlib import Path


class DataMixer:
    """多源数据混合器。"""

    def __init__(self):
        self.sources = {}
        self.weights = {}

    def add_source(self, name, texts, weight=1.0):
        """添加数据源。"""
        self.sources[name] = texts
        self.weights[name] = weight
        print(f"添加数据源 '{name}': {len(texts)} 条 (权重: {weight})")

    def sample(self, n_samples=10000, seed=42):
        """
        按权重混合采样。
        返回混合后的文本列表。
        """
        random.seed(seed)
        names = list(self.sources.keys())
        w = [self.weights.get(n, 1.0) for n in names]
        total_w = sum(w)
        probs = [wi / total_w for wi in w]

        sampled = []
        for _ in range(n_samples):
            name = random.choices(names, weights=probs, k=1)[0]
            sampled.append(random.choice(self.sources[name]))
        return sampled

    def stratified_sample(self, samples_per_source=1000, seed=42):
        """分层采样：每个源采样相同数量。"""
        random.seed(seed)
        sampled = {}
        for name, texts in self.sources.items():
            k = min(samples_per_source, len(texts))
            sampled[name] = random.sample(texts, k) if len(texts) >= k else texts
        total = sum(len(v) for v in sampled.values())
        print(f"分层采样: {total} 条（来自 {len(sampled)} 个源）")
        return sampled

    def get_statistics(self):
        """获取混合数据源统计。"""
        stats = {}
        total_weight = sum(self.weights.values())
        for name, texts in self.sources.items():
            w = self.weights.get(name, 1.0)
            stats[name] = {
                'count': len(texts),
                'weight': w,
                'contribution': w / total_weight * 100 if total_weight > 0 else 0,
            }
        return stats


def main():
    # 模拟多个数据源
    mixer = DataMixer()

    # 源 1: 技术文档
    tech_texts = [
        "The neural network consists of multiple layers of interconnected nodes."
        " Each layer transforms the input data progressively."
        " The output layer produces the final prediction.",
        "Gradient descent is an optimization algorithm that minimizes the loss function."
        " It iteratively adjusts model parameters based on the gradient of the loss.",
        "Attention mechanisms allow models to focus on relevant parts of the input sequence."
        " This is particularly useful for long-range dependencies.",
    ] * 100

    # 源 2: 学术论文摘要
    paper_texts = [
        "We propose a novel transformer architecture for natural language understanding."
        " Our model achieves state-of-the-art results on multiple benchmarks.",
        "This paper presents a comprehensive survey of deep learning techniques in healthcare."
        " We analyze the applications and challenges in medical imaging and diagnosis.",
        "Experimental results demonstrate that our approach outperforms existing methods."
        " The improvement is statistically significant across all evaluated metrics.",
    ] * 100

    # 源 3: 对话数据
    dialog_texts = [
        "User: How do I train a language model?\nAssistant: Start with a small dataset."
        " Use transfer learning to leverage pre-trained models.",
        "User: What is overfitting?\nAssistant: Overfitting occurs when a model memorizes"
        " the training data instead of learning general patterns.",
        "User: Can you explain backpropagation?\nAssistant: Backpropagation computes the"
        " gradient of the loss with respect to each parameter using the chain rule.",
    ] * 100

    mixer.add_source("technical_docs", tech_texts, weight=0.4)
    mixer.add_source("paper_abstracts", paper_texts, weight=0.4)
    mixer.add_source("dialog_data", dialog_texts, weight=0.2)

    # 显示统计
    stats = mixer.get_statistics()
    print("\n数据源统计:")
    for name, s in stats.items():
        print(f"  {name}: {s['count']} 条, 贡献 {s['contribution']:.1f}%")

    # 混合采样
    mixed = mixer.sample(n_samples=100, seed=42)
    print(f"\n混合采样: {len(mixed)} 条")
    print("\n样例:")
    for text in mixed[:3]:
        print(f"  - {text[:80]}...")

    # 分层采样
    stratified = mixer.stratified_sample(samples_per_source=5, seed=42)
    print("\n分层采样:")
    for name, texts in stratified.items():
        print(f"  {name}: {len(texts)} 条")


if __name__ == "__main__":
    main()
