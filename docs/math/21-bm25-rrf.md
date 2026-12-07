# BM25 饱和与 RRF 融合

- 代码锚点: `step21/bm25.py`, `step21/retriever.py`
- 图: `../figures/27-bm25-rrf.png`

## 原理

BM25 的词频项带饱和与长度归一：

```
score(q, d) = Σ_t IDF(t) · [ tf · (k1+1) ] / [ tf + k1 · (1 − b + b · |d|/avgdl) ]
```

- `k1` 控制饱和速度（越大，词频收益越持久）；
- `b` 控制长度归一（`b=0` 关闭）。

RRF（Reciprocal Rank Fusion）只用名次融合多路检索：

```
RRF(d) = Σ_r 1 / (k + rank_r(d))
```

## 推导（要点）

- 当 `tf → ∞`，BM25 项 → `k1+1`（上界），所以关键词堆砌的边际收益递减。
- 当 `tf` 很小时，括号近似 `tf·(k1+1)/(k1·…)`，近似线性——短文档里的首次命中权重最高。
- RRF 的 `1/(k+rank)` 把头部差异压平：第 1 名与第 2 名的贡献比是 `(k+2)/(k+1)`，`k` 越大越接近。

## 几何

左图（固定 `|d|/avgdl = 2`）：`k1` 越大上界越高（`k1+1`）、饱和越慢；`b=0` 时长度归一消失，
同一长文档的分数被抬高。注意若长度比取 1，`b` 的两条线会完全重合——这正是第一版图的错误。
右图：`k=10/60/100` 的 RRF 贡献衰减，`k` 越大，头部与尾部的差距越小（更"民主"）。

## 应用

- `bm25.py`：CJK 二元切分的 BM25；`retriever.py`：BM25 / dense / hybrid(RRF) / MMR。
- Step 21 实测：hybrid 的 recall@5 达 1.00；RRF 让两路检索的排名互补而不需要调权重。

## 参考

- The Probabilistic Relevance Framework: BM25 and Beyond: <https://dl.acm.org/doi/10.1561/1500000019>
- Reciprocal Rank Fusion (Cormack et al., SIGIR 2009): <https://dl.acm.org/doi/10.1145/1571941.1572114>
- Introduction to Information Retrieval (Stanford IR Book): <https://nlp.stanford.edu/IR-book/>
