# Step 26：长期记忆 —— 组织、检索、冲突、遗忘

**一句话**：记忆不是"存起来"，是**决定写什么、何时取代、何时遗忘，以及怎么检索回来**。

## 文件

| 文件 | 作用 |
|---|---|
| `memory_store.py` | 四层语义 + SQLite 热索引 + 追加日志（真相）；去重/冲突/遗忘/重建 |
| `embed.py` | 离线 hash embedder（字符 n-gram），无网络、无模型下载 |
| `vector_index.py` | 向量索引（`vectors.npz`）+ RRF 融合 |
| `eval_retrieval.py` | RQ-02 评测：词法 vs 向量 vs 混合 |
| `eval_multiscope.py` | E5 评测：多作用域结构化记忆 vs 扁平召回（30 题固定） |

## 运行

```bash
cd step26
python eval_retrieval.py          # → results/retrieval.json
python eval_multiscope.py         # → results/e5_multiscope.json
python -m pytest ../tests/test_step26_store.py ../tests/test_step26_vectors.py -q
```

## 数据模型

```json
{"id":"m_…","scope":"user|app|agent","kind":"fact|preference|procedure",
 "content":"…","evidence":3,"confidence":0.8,
 "created_at":"…","last_used":"…","ttl_days":90,
 "supersedes":"m_…","status":"active|archived|conflict|superseded",
 "reason":"写入理由（缺失即拒写）"}
```

## 写入与检索规则

- **去重**：同作用域同内容 → `evidence+1`，不产生新行；
- **冲突**：取代需要 `confidence` 差 ≥ 0.1，否则新条目记为 `conflict`，旧条目继续生效；
- **遗忘**：超过 TTL 记为 `archived`，检索不到但可追溯；
- **检索**：词法（token 重叠）+ 向量（离线 embedder），RRF 融合；
- **重建**：删掉索引后可由 `memory.jsonl` 完整重建。

## 实测（RQ-02，预注册）

| 方法 | hit@3 |
|---|---|
| 纯词法 | 0.6875 |
| 向量 / 混合 | 0.812 |

差值 +0.125，bootstrap 95% CI **[0.000, 0.312]** → 判定 **inconclusive**。
详见 `docs/research/RQ-02.md` 与 `docs/research/RESEARCH_LOG.md`。

**已知局限**：离线 embedder 是词法的，纯同义查询（"night theme"→"dark mode"）全部失败。
下一步是 RQ-02b：换真实 embedding 模型，隔离"架构问题"与"组件问题"。

---

## E5 多作用域记忆（预注册，30 题固定）

预注册见 `docs/research/E5-multiscope.md`。三个作用域各 10 条事实（12 更新 / 12 稳定 / 4 过期 /
2 弱冲突），每个项目在另外两个作用域各有一条同模板干扰项（共 30 目标 + 60 干扰）。

| 臂 | 准确率 | 弱冲突修复 |
|---|---|---|
| `structured_scoped`（状态/TTL + 作用域过滤） | **0.867** | **2/2** |
| `structured_unscoped`（只开状态/TTL） | 0.467 | 2/2 |
| `flat`（只追加、无作用域/状态） | 0.067 | 1/2 |

差值：scoped − flat = **+0.800**，95% CI [0.667, 0.933]；scoped − unscoped = **+0.400**，
95% CI [0.233, 0.567] → 两个假设均 confirmed。4 个错误全是过期题缺少拒答阈值（返回了其他项目事实）。
合成模板语料 + 离线 embedder，效应量不外推到真实语料。
