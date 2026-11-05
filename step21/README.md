# Step 21：RAG 工程化（文档 → 索引 → 召回 → 生成）

> **状态**：📝 规划中（尚未实现）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 21
> **依赖**：Step 11/12 的生成模型；Step 16 的评估口径
> **运行设备**：文档转换/切分/BM25 在 CPU；embedding 与 rerank 建议云端 GPU（≥8GB）
> **目标**：从零搭建一条可增量更新、可评测、可解释的 RAG 工程链路。

---

## 1. 章节定位

RAG 不是「检索一段文本拼进 prompt」这么简单。本章按真实工程顺序展开：

```
原始文档（PDF/DOCX/HTML/PPTX/MD）
   ↓ 1. 文档准备：统一转 Markdown、清洗、OCR
   ↓ 2. 标签化：front-matter + 章节/来源/标签/日期
   ↓ 3. 结构化切分：标题层级、表格/代码保护、overlap
   ↓ 4. 向量化：embedding、批处理、归一化、缓存
   ↓ 5. 索引：BM25 倒排 + dense 向量索引（可混合）
   ↓ 6. 召回：query 改写、hybrid、RRF、rerank、MMR
   ↓ 7. 生成：证据编号、引用、拒答
   ↓ 8. 评测：recall@k / MRR / nDCG / answer / citation / latency
   ↓ 9. 工程化：增量索引、版本、CLI 阶段、可观测性
```

Agent（Step 22）会把这条链路封装成工具，但本章必须先独立可测。

---

## 2. 学习目标

1. 把 PDF/DOCX/HTML/PPTX 批量转换为干净的 Markdown（含表格/代码/标题）
2. 设计文档与 chunk 两级元数据（标签、来源、章节、时间）
3. 做结构感知切分，保证不丢文本、不切断代码块/表格
4. 训练/加载 embedding，构建可增量更新的向量索引
5. 实现 BM25 + dense 混合召回、RRF 融合与 rerank
6. 用 recall@k / MRR / nDCG / 引用准确率评估检索与生成
7. 处理无证据拒答、长文档截断、索引版本与缓存

---

## 3. 交付物

```
step21/
├── configs/
│   └── default.yaml       # 路径、chunk 参数、embedding 模型、检索参数
├── prepare_docs.py        # PDF/DOCX/HTML/PPTX/MD → Markdown + 清洗 + OCR
├── tag_docs.py            # front-matter / 元数据 / 标签体系
├── chunk_docs.py          # 结构感知切分 + overlap + 字符覆盖校验
├── embed_index.py         # embedding 批处理、归一化、缓存、索引构建
├── bm25.py                # 从零实现 BM25 + 倒排索引
├── retriever.py           # BM25 / dense / hybrid(RRF) / rerank / MMR
├── rag_pipeline.py        # 召回 → prompt(编号) → 生成 → 引用/拒答
├── eval_rag.py            # recall@k / MRR / nDCG / answer / citation
├── requirements.txt       # 转换/embedding 依赖分层注明
├── step-21-rag.md         # 中文教程
└── tests/test_step21_rag.py
```

---

## 4. 各阶段实现要点

### 4.1 文档准备（其它文档 → Markdown）

- 支持：`.pdf`、`.docx`、`.html/.htm`、`.pptx`、`.md`
- 工具：
  - PDF：`pdfplumber` / `pymupdf`；扫描件走 OCR（`tesseract`，可选）
  - DOCX：`python-docx` 或 `pandoc`
  - HTML：`beautifulsoup4` + `markdownify`
  - PPTX：`python-pptx`（按 slide 输出）
- 清洗：去页眉页脚、水印、重复空行、不可见字符
- 输出：`data/docs_md/{doc_id}.md` + `data/docs_manifest.jsonl`
- **验收**：至少 3 种格式各 1 个样例，标题/表格/代码块保留；转换失败有日志

### 4.2 标签化

- 文档级 front-matter：
  ```yaml
  ---
  doc_id: ...
  title: ...
  source: ...
  tags: [llm, dpo]
  created_at: ...
  ---
  ```
- chunk 级元数据：`doc_id`、`section_path`（如 `3.2 > 损失函数`）、`char_span`、`tags`
- 标签来源：目录规则 + 关键词 + 可选 LLM 辅助（需人工抽检）
- **验收**：schema 校验 100% 通过；标签覆盖率与 Top-N 分布写入报告

### 4.3 结构化切分

- 优先按标题层级切；超长段落再按句子/窗口切
- 保护代码块、表格、公式，不跨块切断
- `max_tokens=512`、`overlap=64`（可配）
- **字符覆盖校验**：所有非空白字符必须出现在某个 chunk 中
- 输出 `data/chunks.jsonl`（chunk_id / text / metadata）

### 4.4 向量化与索引

- embedding 模型：`BAAI/bge-small-zh`（默认，CPU 可跑）或云端更大模型
- 批处理 + L2 归一化 + 结果缓存（内容 hash → 向量）
- 索引：
  - dense：numpy 矩阵（小规模）或 FAISS（可选）
  - sparse：BM25 倒排
- 增量更新：按 `doc_id` 删除旧向量/旧 chunk，再插入新版本
- **验收**：同文本重复 embedding 命中缓存；索引文件带版本号

### 4.5 召回与重排

- query 预处理：归一化、可选改写/扩展
- 混合召回：BM25 top-N + dense top-N
- 融合：RRF（Reciprocal Rank Fusion）
- 重排：可选 cross-encoder / 规则 rerank
- 多样性：MMR（避免同一段重复）
- 输出 top-k 证据 + 分数 + 来源

### 4.6 生成、引用与拒答

- Prompt 模板：证据编号 `[1] [2] ...`，要求「答案 + 引用编号」
- 证据长度预算：按 token 截断，优先高分
- 拒答：top-1 分数 / 融合分数低于阈值 → 「根据现有资料无法回答」
- 引用校验：输出编号必须存在于证据列表

### 4.7 评测

| 指标 | 说明 |
|------|------|
| recall@k | 标注证据是否在 top-k |
| MRR / nDCG@k | 排序质量 |
| answer accuracy | 规则/关键词/人工抽检 |
| citation accuracy | 引用编号与证据一致 |
| abstention | 无答案问题的拒答率 |
| latency | 检索 / 重排 / 生成分段耗时 |

---

## 5. 计划运行方式

```bash
cd step21

# 1) 文档 → Markdown
python prepare_docs.py --input ../docs --out data/docs_md --manifest data/docs_manifest.jsonl

# 2) 标签化
python tag_docs.py --input data/docs_md --out data/docs_tagged.jsonl

# 3) 切分
python chunk_docs.py --input data/docs_tagged.jsonl --out data/chunks.jsonl \
  --max-tokens 512 --overlap 64 --check-coverage

# 4) 向量化 + 索引
python embed_index.py --chunks data/chunks.jsonl --model BAAI/bge-small-zh \
  --out data/index --device cuda

# 5) 单次查询（混合召回 + 重排）
python retriever.py --query "DPO 的 beta 如何影响训练？" --mode hybrid --top-k 10 --rerank
python rag_pipeline.py --query "DPO 的 beta 如何影响训练？" --top-k 5

# 6) 批量评测
python eval_rag.py --dataset data/qa.jsonl --top-k 5 --out results/rag_eval.json
```

---

## 6. 验收标准

| 指标 | 目标 |
|------|------|
| 文档转换 | 3 种格式样例的标题/表格/代码保留 |
| 标签 | schema 100% 通过；标签分布有报告 |
| 切分 | 字符覆盖率 100%；代码/表格不被切断 |
| 索引 | dense/sparse 均可构建；重复 embedding 命中缓存 |
| recall@5 | 自建 QA 集 ≥ 0.7 |
| hybrid | 优于单一 BM25 或 dense |
| 引用 | 引用编号与证据一致 |
| 拒答 | 无证据问题能拒答 |
| 增量 | 更新单文档后索引版本递增，旧 chunk 被删除 |

---

## 7. 测试计划

- 转换器：小样本 PDF/DOCX/HTML 的标题、表格、代码块
- front-matter 解析与 schema 校验
- chunk 边界：不丢字符、不切代码块、overlap 正确
- BM25 打分与手算一致
- embedding 归一化与维度；缓存命中
- RRF 融合排序稳定；MMR 去重
- 拒答阈值触发
- 增量索引：删除/新增后检索结果正确
- 评测指标在合成数据上的正确性

---

## 8. 工程化与运维

- **CLI 阶段化**：prepare / tag / chunk / embed / index / query / eval 可单独运行
- **配置**：`configs/default.yaml` 固定所有路径与参数
- **版本**：索引目录带 `version` 与 `manifest`，支持回滚
- **缓存**：文档 hash、embedding hash、检索结果缓存
- **日志**：每阶段记录耗时、条数、失败文件
- **服务化**：可被 Step 17 的 FastAPI 或 Step 22 的 Agent 调用

---

## 9. 风险与局限

- PDF 版式复杂（双栏/扫描件），转换质量不稳定，需要人工抽检
- 中文分词对 BM25 影响大；字符 bigram 是稳妥基线
- embedding 模型下载与显存；小模型检索质量有限
- 自建 QA 集小，recall 置信区间宽，需报告样本数
- 长文档证据会挤占生成上下文，需要长度预算与截断策略

---

## 10. DoD

- [ ] 所有入口 `--help` 正常
- [ ] CPU 可完成 prepare/tag/chunk/BM25 smoke；embedding 可 CPU 小模型
- [ ] 产出 `data/index/`、`results/rag_eval.json`
- [ ] 教程覆盖 9 个阶段与工程化细节
- [ ] `tests/test_step21_rag.py` 通过
- [ ] 根 `README.md` / `AGENTS.md` 登记
