# Step 21：RAG 工程化（文档 → 索引 → 召回 → 生成）

> **状态**：✅ v1 已实现（5 种格式转换、604 chunk 索引、BM25+dense 混合检索、学习型重排、引用/拒答、增量版本）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 21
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
| BM25 | 0.950 | 0.724 | 0.790 | 8.0 ms |
| dense (LSA) | 0.950 | 0.667 | 0.735 | 6.9 ms |
| **hybrid (RRF, dense 权重 1.5)** | **1.000** | **0.749** | **0.811** | 8.2 ms |
| hybrid + 规则重排 | 0.850 | 0.739 | 0.766 | 8.9 ms |

三条结论：

1. **hybrid 在召回与排序上都最好**：recall 1.00、MRR 0.749；dense 的 MRR 最低（0.667）。
2. **规则重排是负结果**：把 recall 从 1.00 打到 0.85（详见 §5.1）。
3. 纯 BM25 的 MRR 高于 dense，说明本语料里专有名词匹配仍然重要。

### 5.1 自建语料：三种重排都证不出能力

`rerank.py`（8 特征 logistic）与 `rerank_ce.py`（cross-encoder）都在同一批 20 条 QA 上评测；
训练标签全合成（章节标题/正文首句 → 本段），QA 从不参与训练。

**先看天花板**：hybrid 的 recall@5 = 1.00。20 条问题的正确文档全部已在 top-5，
端到端不可能再提高召回；要测"提升能力"，只能构造受控探针。

`probe_rerank.py`：把正确块人为放到第 6–20 位，看能否拉进 top-5：

| 重排器 | 提升率（进 top-5） |
|--------|--------------------|
| 融合原序（对照） | 0/20（构造即为 0） |
| 特征 logistic | 3/20（0.15） |
| cross-encoder（1 epoch，2.8k 合成对） | 4/20（0.20） |

端到端（20 条 QA）：

| 用法 | recall@5 | MRR |
|------|----------|-----|
| hybrid | **1.000** | 0.749 |
| 规则重排 | 0.850 | 0.739 |
| 学习型，池 20 | 0.900 | 0.698 |
| 学习型，池 10 | 0.950 | 0.685 |
| 学习型，top-5 内重排 | 0.950 | 0.767 |

**结论（不夸大）**：没有一种重排在召回或排序上稳定超过融合基线。
top-5 内重排的 MRR +0.018 伴随 recall −5pp（1 条被挤出），bootstrap CI [−0.03, +0.08] 跨 0。
三次尝试的一致发现是：**重排器会重排，不会发现**。要让它"发现"，需要真实标注的相关性数据
（而不是章节标题合成对），或者一个更弱、候选池更脏的检索器来制造提升空间。

这条负结果保留在代码与结果文件里（`results/rerank_eval.json`、`rerank_probe.json`、
`rerank_ce.json`），没有为了好看去调私有测试集。
真正的能力证据在 §5.2：换成预训练打分器后，同一批候选上 recall@5 +4.33pp（CI 不含 0）。

### 5.2 有真实标注也救不了：SciFact 对照实验

公开的 BEIR/SciFact 自带**人工 qrels**（5,183 篇摘要、809 条训练 query、300 条测试 query），
不需要我们标注。BM25 基线 recall@5 = **0.740**、MRR 0.638，top-50 天花板 0.880 —— 有 14pp 空间。

用 809 条真实 qrels 训练特征重排（5,172 对），测试集：

| | recall@5 | MRR |
|---|---|---|
| BM25 原序 | 0.740 | 0.638 |
| 特征重排 | 0.743 | 0.639 |

**+0.3pp，等于没有。** cross-encoder 更差：验证集 recall@5 掉到 0.10–0.15（接近随机），
测试集 0.257，不如不排。

结论：**瓶颈不是标注，而是预训练**。为了验证这一点，把打分器换成托管 API 的预训练
`bge-reranker-v2-m3`（硅基流动，免费），其余评测代码一行不改：

| SciFact（300 query，pool=50） | recall@5 | MRR |
|---|---|---|
| BM25 原序 | 0.740 | 0.638 |
| 从零训练（本地） | 0.743 | 0.639 |
| **预训练 bge-reranker-v2-m3（API）** | **0.783** | **0.702** |

配对 bootstrap（2000 次，按 query）：recall@5 **+4.33pp，95% CI [1.00, 8.00]**；
MRR **+6.41pp，95% CI [3.21, 9.63]**。300 条里 65 条变好、37 条变差、198 条不变。

**这才是重排能力的证据**：同样的数据、同样的候选池、同样的指标，唯一变化是打分器有没有预训练。
从零模型 + 809 条标注不行，预训练模型 + 0 条标注行——数据不是瓶颈，预训练才是。

复现：`python scifact_rerank.py --data-dir <scifact>`（数据下载地址见脚本 docstring，
脚本不自动联网）。

#### 5.2.1 API 版本（硅基流动，已实测）

- `step21/siliconflow.py`：`bge-reranker-v2-m3`（免费、8k 上下文）客户端，批 64、429/5xx 退避重试；
- `scifact_rerank.py --backend sf`：同一评测口径，只把打分器换成 API；
- 无 Key 时 `--backend mock` 可跑通全链路（确定性词面打分，**不作为实验证据**）。

实测消耗：470 次 HTTP 调用（300 条 query + 重试）、15,000 个文档、370s。
免费模型成本 0；Pro 通道按 ~90 万 token 估算约 ¥0.06。

```bash
export SILICONFLOW_API_KEY=sk-...
python siliconflow.py --check
python scifact_rerank.py --backend sf --data-dir ./scifact --out results/scifact_sf.json
```

配置、限流、常见错误见 [docs/siliconflow-rerank.md](docs/siliconflow-rerank.md)。

---

## 6. 引用、拒答与增量

| 指标 | 实测 |
|------|------|
| 引用编号合法率（18 条实际作答） | **1.000** |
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
# 21 passed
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
| recall@5 | ≥ 0.7 | **1.000** | ✅ |
| hybrid 优于单路 | 是 | recall 1.00 vs 0.95/0.95；MRR 0.749 vs 0.724/0.667 | ✅ |
| 重排优化 | 证明有效 | 预训练 API：recall@5 0.740→0.783（+4.33pp，CI 不含 0），MRR +6.41pp | ✅ |
| 引用一致 | 编号合法 | 1.000（n=18） | ✅ |
| 拒答 | 能拒答 | 0.800，且 0 误拒 | ⚠️ 1/5 漏拒 |
| 增量 | 版本递增、旧块删除 | 版本 +1，604→592，命中 0 | ✅ |
| 缓存 | 重复文本命中 | 320/604 命中 | ✅ |

---

## 10. 局限

- dense 是 LSA，不是语义 embedding；换 bge-small 需要下载模型，效果会更好但失去离线可复现。
- QA 只有 25 条（20 可答 + 5 不可答），recall 的置信区间仍然很宽，不能外推到"RAG 效果"。
- 重排器只有 8 个词面特征、训练标签来自章节标题；它无法处理"同义改写"和"跨段推理"，
  这也是池扩大会掉召回的原因。SciFact 对照说明：即使换成真实 qrels，从零训练的小模型仍然不够，
  缺的是预训练（如 bge-reranker）而不是标注——换成预训练 API 后立刻出现 +4.3pp。
- 文档级相关性比 chunk 级宽松：命中同一文档即算相关，没有标注"哪一段是答案"。
- 拒答是词面启发式，遇到"词都在、答案不在"的问题（GPT-5 参数）会漏。
- PDF 只做文本抽取，双栏/表格/扫描件不还原；OCR 未实现。
- 回答是抽取式（top-1 证据的最佳句 + `[1]`），没有接生成模型：Step 12 的 char 级模型在 Step 16
  的评测里 EM≈0，接上去只会产生伪造答案；接口保留但默认不启用。
