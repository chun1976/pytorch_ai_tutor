# 语料统计：Zipf、长度分布与 MinHash

- 代码锚点: `step09/data_dedup.py`, `step09/tokenizer_train.py`
- 图: `../figures/09-corpus-zipf-minhash.png`

- 附加图: `../figures/12-token-lengths.png`

## 原理

词频与名次近似幂律（Zipf）：

```
f(r) ∝ r^(−s)
```

MinHash 用 `k` 个最小哈希估计 Jaccard 相似度，两集合被判定为"碰撞"的概率：

```
P = 1 − (1 − s)^k
```

## 推导（要点）

- 在 log-log 上拟合斜率即 `−s`；斜率越陡，语料越集中在少数高频词。
- MinHash 的无偏性来自"最小哈希与随机采样同分布"，因此碰撞频率就是相似度的估计。
- `k` 越大，对高相似度越敏感、误判越低，但计算量线性增长——去重阈值与 `k` 要一起定。

## 几何

图 09：左图是排名的双对数曲线与拟合斜率；右图是 `k=1/4/16` 时碰撞概率随相似度的变化。
图 12（Step 09 章节）：词长分布与 ASCII/CJK 计数，解释 char-level 词表覆盖。

## 应用

- `data_dedup.py`：MinHash 去重；`tokenizer_train.py`：词表大小与覆盖率权衡。
- 配比（mixture）与去重都会改变训练分布，指标要在同一份语料指纹下比较。

## 参考

- Introduction to Information Retrieval (Stanford IR Book): <https://nlp.stanford.edu/IR-book/>
- Mining of Massive Datasets (MMDS，MinHash 章节): <http://www.mmds.org/>
- Stanford CS246（大规模数据挖掘）: <https://web.stanford.edu/class/cs246/>
