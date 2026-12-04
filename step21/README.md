# Step 21：RAG 工程化（文档 → 索引 → 召回 → 生成）

> **状态**：✅ v1 已实现（5 种格式转换、604 chunk 索引、BM25+dense 混合检索、学习型重排、引用/拒答、增量版本）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 21
> **依赖**：仓库内 39 份 Markdown 文档作为语料；无需下载模型（dense 用本地 LSA）
> **运行设备**：全流程 CPU（建索引约 10s，评测约 30s）
> **教程**：[step-21-rag.md](step-21-rag.md)

---

## 1. 定位

RAG 不是"检索一段文本拼进 prompt"。本章把链路拆成可单独运行、可单独测试的 9 个阶段，
并在 15 条自建 QA 上给出检索/引用/拒答/增量的数字。

**范围声明**：语料是本仓库的 39 份技术文档；dense 检索是本地训练的 hashed TF-IDF → SVD（LSA），
不是 bge/OpenAI embedding。这样做的原因：离线可复现、无模型下载，且本章的重点是索引与评测管线。

---

## 2. 目录

```
step21/
├── configs/default.yaml   # 路径、chunk、embed、retrieve 参数
├── make_samples.py        # 生成 md/html/docx/pptx/pdf 五种格式样例（可复现）
├── prepare_docs.py        # 转换 + 清洗 + manifest
├── tag_docs.py            # front-matter + 标签规则 + schema 校验
├── chunk_docs.py          # 结构感知切分 + 代码块保护 + 覆盖校验
├── bm25.py                # 从零实现 BM25（CJK 字 bigram + ASCII word）
├── embed_index.py         # hashed TF-IDF → SVD、缓存、版本化索引
├── retriever.py           # bm25 / dense / hybrid(RRF) / MMR / 启发式 rerank
├── rag_pipeline.py        # 证据编号 + 抽取式回答 + 引用校验 + 拒答
├── eval_rag.py            # recall@5 / MRR / nDCG@5 / 引用 / 拒答 / 增量
├── qa/qa.jsonl            # 10 条可答 + 5 条不可答
├── results/rag_eval.json
└── step-21-rag.md
```

---

## 3. 语料与转换

| 项 | 数值 |
|----|------|
| 输入文档 | 39（仓库 docs + step10–20 的 README/教程 + 5 个格式样例） |
| 格式覆盖 | md / html / docx / pptx / pdf 全部成功 |
| 清洗 | 零宽字符、行尾空白、连续空行 |
| 转换失败 | 0 |

五种格式的样例由 `make_samples.py` 生成（含同一组事实、表格、代码块），
PDF 样例用英文（未嵌入 CJK 字体，避免把字体问题伪装成转换问题）。

---

## 4. 切分

| 指标 | 实测 |
|------|------|
| chunk 数 | **604** |
| 字符覆盖失败 | **0** |
| 超过 1.5×max 的块 | 3（都是代码块；宁可超长也不切断） |
| 中位长度 | 283 字符 |

切分是**span 级**的：每个 chunk 是原文的连续区间，覆盖性由三条不变量保证
（首块从头开始、相邻块不产生空隙、末块到结尾）；标题在代码围栏内时不当作章节边界。

---

## 5. 检索结果（top-5，文档级相关性）

| 模式 | recall@5 | MRR | nDCG@5 | 平均耗时 |
|------|----------|-----|--------|----------|
| BM25 | 0.800 | 0.630 | 0.671 | 8.0 ms |
| dense (LSA) | **0.850** | 0.617 | 0.676 | 6.9 ms |
| **hybrid (RRF, dense 权重 1.5)** | **0.850** | **0.662** | **0.708** | 8.2 ms |
| hybrid + 启发式 rerank | 0.700 | 0.660 | 0.669 | 8.9 ms |

三条结论：

1. **hybrid 的收益在排序而不是召回**：recall 与 dense 持平（0.85），MRR 从 0.617 提到 0.662。
2. **启发式 rerank 是负结果**：规则重排把 recall 从 0.85 打到 0.70（详见 §5.1）。
3. 纯 BM25 接近 dense，但 MRR 最低；dense 对同义改写更稳。

### 5.1 重排优化：从"有害"到"只排序不筛选"

`rerank.py` 是一个**学习型重排器**（8 个特征 → logistic 回归），训练标签完全合成：

- query = 章节标题，正例 = 该章节的 chunk，负例 = 随机块 + BM25 难负例（3,220 对）；
- **20 条 QA 只做测试**，从未参与训练。

四种用法在同一批 QA 上对比：

| 用法 | recall@5 | MRR | nDCG@5 | 说明 |
|------|----------|-----|--------|------|
| hybrid（不重排） | **0.850** | 0.662 | 0.708 | 基线 |
| 规则重排（Step 21 原版） | 0.700 | 0.660 | 0.669 | 负结果 |
| 学习型，候选池 20 | 0.750 | 0.613 | 0.648 | 会挤掉正确块 |
| 学习型，候选池 10 | 0.800 | 0.598 | 0.649 | 同上 |
| **学习型，只重排融合 top-5** | **0.850** | **0.692** | **0.731** | 成员不变、只改顺序 |

结论（不夸大）：

- **重排器擅长排序，不擅长发现**。让它从 20 个候选里选 5 个，会丢掉融合已经找对但排序靠后的块；
  只在 top-5 内部重排，recall 保持不变，MRR +0.030、nDCG +0.023。
- 这个提升很小：20 条问题里 **3 条变好、0 条变坏、17 条不变**，bootstrap 95% CI 是 **[0.000, 0.083]**，
  下界触 0。只能写"方向一致的小幅改善"，不能写"显著提升"。
- 规则重排的失败不是偶然：它用 token 覆盖率给长文档加权，把"词很全但没答案"的块顶上去。

---

## 6. 引用、拒答与增量

| 指标 | 实测 |
|------|------|
| 引用编号合法率（20 条可答） | **1.000** |
| 不可答拒答率（5 条） | **0.800**（4/5） |
| 可答误拒率 | **0.000** |
| 增量删除后旧文档命中 | **0**（chunks 604 → 592，版本 +1） |

拒答用的是**词面支持度**：`0.5·未见词比例 + 0.5·(1−top1 覆盖率)`，阈值 0.46。
不用向量分数阈值，因为实测不可分——"今天北京天气"的 dense 最高分 0.544，比一半可答问题还高。
仍未拒掉的那条是"GPT-5 参数数量"：查询词几乎都在语料里出现过，只是没有答案。

---

## 7. 运行

```bash
cd step21 && source ../.env/bin/activate
export CUDA_VISIBLE_DEVICES=""

python make_samples.py
python prepare_docs.py --input data/samples ../docs ../step10 ../step11 ../step12 \
    ../step13 ../step14 ../step15 ../step16 ../step17 ../step18 ../step19 ../step20 \
    --out data/docs_md --manifest data/docs_manifest.jsonl
python tag_docs.py
python chunk_docs.py --max-chars 800 --overlap 96
python embed_index.py

python retriever.py --query "KV cache 的显存怎么算" --mode hybrid --top-k 3
python rerank.py                 # 训练学习型重排器（3,220 对，秒级）
python eval_rerank.py            # 三档对照 + 只排序模式
python rag_pipeline.py --query "DPO 的 beta 如何影响训练" --show-prompt
python eval_rag.py
```

增量：

```bash
python embed_index.py --drop-doc docs__tensorboard-guide.md   # 版本 +1，旧 chunk 移除
```

---

## 8. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step21_rag.py -q
# 17 passed
```

覆盖：五种格式转换（含表格/代码）、front-matter 与 schema、切分覆盖与代码块保护、
围栏内标题不切分、BM25 手算一致性、CJK 分词、RRF 一致性偏好、MMR 去重、
词面拒答、编号 prompt、文档级相关性、增量删除与版本递增。

---

## 9. 验收对照

| 指标 | 目标 | 实测 | 结论 |
|------|------|------|------|
| 3 种格式转换 | 标题/表格/代码保留 | 5 种格式，39 文档 0 失败 | ✅ |
| 切分覆盖 | 100% | 0 失败 | ✅ |
| recall@5 | ≥ 0.7 | **0.850** | ✅ |
| hybrid 优于单路 | 是 | MRR 0.662 vs 0.630/0.617；recall 与 dense 持平 | ✅（排序收益） |
| 重排优化 | 不劣于基线 | 只重排 top-5：recall 0.85 不变，MRR +0.030（CI 触 0） | ⚠️ 小幅、方向一致 |
| 引用一致 | 编号合法 | 1.000（n=20） | ✅ |
| 拒答 | 能拒答 | 0.800，且 0 误拒 | ⚠️ 1/5 漏拒 |
| 增量 | 版本递增、旧块删除 | 版本 +1，604→592，命中 0 | ✅ |
| 缓存 | 重复文本命中 | 320/604 命中 | ✅ |

---

## 10. 局限

- dense 是 LSA，不是语义 embedding；换 bge-small 需要下载模型，效果会更好但失去离线可复现。
- QA 只有 25 条（20 可答 + 5 不可答），recall 的置信区间仍然很宽，不能外推到"RAG 效果"。
- 重排器只有 8 个词面特征、训练标签来自章节标题；它无法处理"同义改写"和"跨段推理"，
  这也是池扩大会掉召回的原因。
- 文档级相关性比 chunk 级宽松：命中同一文档即算相关，没有标注"哪一段是答案"。
- 拒答是词面启发式，遇到"词都在、答案不在"的问题（GPT-5 参数）会漏。
- PDF 只做文本抽取，双栏/表格/扫描件不还原；OCR 未实现。
- 回答是抽取式（top-1 证据的最佳句 + `[1]`），没有接生成模型：Step 12 的 char 级模型在 Step 16
  的评测里 EM≈0，接上去只会产生伪造答案；接口保留但默认不启用。
