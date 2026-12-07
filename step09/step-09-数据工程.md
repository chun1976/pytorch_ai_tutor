# Step 09：数据工程从零开始

## 学习目标

- 掌握文本 Tokenizer 的构建与训练
- 学会数据去重策略（精确 + 模糊）
- 掌握多源数据混合方法
- 建立完整的预处理管道

## 数据工程流程

```
原始语料 → 预处理清洗 → 去重 → 分词 → 混合 → 训练数据
```

## 1. Tokenizer 训练

### 原理

Tokenizer 是 NLP 的基石。将原始文本转化为模型可以理解的 token IDs。

- **字符级（Char-level）**：每个字符一个 token，词汇表小，但序列长
- **BPE（Byte-Pair Encoding）**：从字符开始，迭代合并最常出现的字符对

### 用法

```bash
# 字符级
python step09/tokenizer_train.py --mode char

# BPE（推荐）
python step09/tokenizer_train.py --mode bpe --vocab-size 5000

# 使用自定义语料
python step09/tokenizer_train.py --corpus data/corpus.txt
```

### 保存与加载

```python
from tokenizer_train import SimpleTokenizer

# 训练
tokenizer = SimpleTokenizer(vocab_size=5000)
tokenizer.train_bpe(texts)
tokenizer.save("data/tokenizer.json")

# 加载
tokenizer = SimpleTokenizer.load("data/tokenizer.json")
tokens = tokenizer.encode("Hello world")
text = tokenizer.decode(tokens)
```

## 2. 数据去重

### 精确去重

最简单直接，去除完全重复的文本。

```bash
python step09/data_dedup.py --method exact
```

### 模糊去重（SimHash）

使用 SimHash 算法检测语义相近的文本。汉明距离 ≤ 3 视为重复。

```bash
python step09/data_dedup.py --method simhash --threshold 3
```

### 去重效果

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| 精确去重 | 快速、准确 | 无法检测语义重复 | 数据质量高、重复少 |
| SimHash | 检测语义重复 | 有假阳性 | 大规模爬取数据 |

## 3. 数据混合

### 原理

不同来源的数据具有不同的分布和质量。混合训练可以提高模型的泛化能力。

```python
from data_mixture import DataMixer

mixer = DataMixer()
mixer.add_source("tech_docs", tech_texts, weight=0.4)
mixer.add_source("papers", paper_texts, weight=0.4)
mixer.add_source("dialog", dialog_texts, weight=0.2)

# 混合采样
mixed = mixer.sample(n_samples=10000)
```

### 权重设置建议

| 数据类型 | 推荐权重 | 说明 |
|----------|----------|------|
| 高质量论文/文档 | 0.4-0.5 | 知识密度高 |
| 对话数据 | 0.2-0.3 | 语言自然 |
| 代码数据 | 0.1-0.2 | 逻辑性强 |
| 网页数据 | 0.1-0.2 | 覆盖广、噪声多 |

## 4. 预处理管道

### 处理流程

```
原始文本
  ↓
Unicode 规范化
  ↓
去除 HTML / URL / 多余空白
  ↓
长度过滤
  ↓
JSONL 输出
```

### 用法

```bash
python step09/data_preprocess.py \
    --input data/some_real_text.txt \
    --output data/cleaned.jsonl \
    --min-length 10 \
    --max-length 500
```

## 完整示例

```bash
# 1. 预处理
python step09/data_preprocess.py --input data/raw.txt --output data/cleaned.jsonl

# 2. 去重
python step09/data_dedup.py --corpus cleaned.jsonl

# 3. 训练 tokenizer
python step09/tokenizer_train.py --corpus data/corpus_deduped.txt

# 4. 混合训练数据
python step09/data_mixture.py
```

## 下一步

- **Step 10+**：进入进阶主题（RLHF、微调、部署等）
- **Step 06**：回顾 PyTorch 核心机制（autograd/Hook/调度器）

---

## 数学视角：语料是幂律的，去重是概率的

![zipf](../docs/figures/09-corpus-zipf-minhash.png)

- **原理**：词频服从 Zipf（log-log 近似直线）；MinHash 用 `k` 个哈希把"相似度"变成"碰撞概率"。
- **几何**：左图斜率就是幂指数，越陡说明越集中；右图 `P=1−(1−s)^k`，k 越大对高相似越敏感。
- **应用**：`data_dedup.py`（MinHash）、`data_mixture.py`（配比）、`tokenizer_train.py`（词表大小 vs 覆盖）。
- **边界**：Zipf 在图示语料上成立不代表所有语料成立；长尾截断会改变训练分布。
