# Step 09：数据工程

从零构建语言模型训练所需的完整数据流水线：分词 → 去重 → 混合 → 预处理 → 梯度累积与长序列打包。本步是后续 Step 10（Scaling Laws）和 Step 12（预训练）的数据基础。

**前置依赖**：已完成 Step 01–08，熟悉 PyTorch 张量操作与 DataLoader；无需 GPU（全部可 CPU 运行）。

---

## 快速开始

```bash
cd step09

# 1) 训练自定义 Tokenizer（字符级 / BPE 两种模式）
../.env/bin/python tokenizer_train.py --vocab-size 5000 --corpus some_real_text.txt --output data/tokenizer.json --mode bpe

# 2) 数据去重（exact / SimHash / MinHash 三种方法）
../.env/bin/python data_dedup.py --corpus test_corpus_repeated.txt --method exact
../.env/bin/python data_dedup.py --corpus some_real_text.txt --method simhash --threshold 5

# 3) 多源数据混合（分层采样 + 加权采样）
../.env/bin/python data_mixture.py

# 4) 数据预处理管道（长度过滤）
../.env/bin/python data_preprocess.py --input some_real_text.txt --output data/clean.txt --min-length 10 --max-length 500

# 5) 梯度累积 Demo（固定 batch，等效大 batch）
../.env/bin/python gradient_accumulation.py

# 6) 长序列打包 Demo（多条短序列打包成一条，含跨序列掩码）
../.env/bin/python long_sequence_packing.py
```

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `tokenizer_train.py` | 训练自定义 Tokenizer（char / bpe 两种模式），输出 JSON 格式词表 |
| `tokenizer_train.py-explain.py` | 教学版，带详细中文注释 |
| `data_dedup.py` | 数据去重工具，支持 exact / SimHash / MinHash 三种方法 |
| `data_dedup.py-explain.py` | 教学版 |
| `data_mixture.py` | 多源数据混合：分层采样 + 加权采样，演示合成数据源配置 |
| `data_preprocess.py` | 预处理管道：长度过滤、空白规范化等 |
| `data_preprocess.py-explain.py` | 教学版 |
| `gradient_accumulation.py` | 梯度累积 Demo：微批次 × 累积步数 = 有效大批次 |
| `long_sequence_packing.py` | 长序列打包 Demo：多条短序列打包，自动生成 causal + 跨序列掩码 |
| `sentencepiece_tokenizer.py` | SentencePiece 风格分词参考实现 |
| `some_real_text.txt` | 示例语料（英文技术文本） |
| `test_corpus_repeated.txt` | 含重复行的测试语料（用于去重验证） |
| `requirements.txt` | Step 9 额外依赖（如有） |
| `test/download_oscar.py` | 下载 OSCAR 子集示例 |
| `test/prepare_hf_corpus.py` | HuggingFace datasets 格式语料准备 |
| `step-09-数据工程.md` | 详细教程文档 |
| `data/` | HF dataset cache（gitignored，首次运行时自动创建） |

---

## 产出

| 类型 | 路径 | gitignored？ |
|------|------|-------------|
| Tokenizer 词表 | `data/tokenizer.json`（由 tokenizer_train.py 生成） | ✅ |
| HF dataset cache | `data/` 子目录 | ✅ |
| 预处理输出 | `data/clean.txt`（由 data_preprocess.py 生成） | ✅ |
| 去重统计 | 控制台输出 | — |

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step09_data.py -q
```

---

## 详细教程

📖 [step-09-数据工程.md](./step-09-数据工程.md)

---

## 常见问题

**Q1：tokenizer_train.py --mode char 和 --mode bpe 有什么区别？**  
char 模式将每个字符视为独立 token，词表即全部出现过的字符；bpe 模式学习子词单元，更适合词汇量大的语料。

**Q2：data_dedup.py 的三种去重方法各适合什么场景？**  
exact 适合小语料快速去重；SimHash 适合大规模近似去重（速度更快）；MinHash 适合需要设置哈希函数数量的精细场景。

**Q3：gradient_accumulation 和 long_sequence_packing 必须配合使用吗？**  
不必须，两者是独立优化技术：前者解决显存不足时等效大 batch 的问题，后者解决短序列浪费计算的问题。实际训练中通常同时使用。

**Q4：这些脚本在 CPU 上能跑吗？**  
完全可以。Step 09 不涉及模型训练，全部为数据处理逻辑，CPU 即可运行。
