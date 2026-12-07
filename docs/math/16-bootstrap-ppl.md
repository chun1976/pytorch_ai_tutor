# Bootstrap 置信区间与 PPL / BPC

- 代码锚点: `step16/metrics.py`, `step16/eval_harness.py`
- 图: `../figures/25-bootstrap-ci.png`

## 原理

**Bootstrap**：从样本中有放回重采样 `B` 次，得到统计量的经验分布，取 2.5%/97.5% 分位作 95% CI。

**PPL 与 BPC**：交叉熵以自然对数为单位，则

```
PPL = exp(CE_nats)          # 每 token 平均负对数似然取指数
BPC = CE_nats / ln 2 / (chars per token)
```

BPC 把"每 token"换成"每字符"，因此**跨分词器可比**。

## 推导（要点）

- 交叉熵 `CE = −(1/T)Σ log p(x_t)`；PPL 就是它的指数，等价于"每次预测在多少候选里均匀猜"。
- 同一段文本，分词器把字符压成 token 的比例不同：PPL 会随词表变化，BPC 不会。
- Bootstrap 的一致性依赖样本独立同分布；对话/长文档有相关性时，CI 会偏窄（覆盖率 < 95%）。

## 几何

左图：n=30 时 bootstrap 均值的分布与 95% 区间（红色虚线），黑线是真值。
右图：模拟 200 次的**覆盖率**——n=5 时约 0.82、n=10 约 0.87，n≥20 才接近 0.95。这正是"小样本只报 CI、不做强结论"的依据。

## 应用

- `metrics.py`：PPL、BPC、EM/F1、bootstrap CI。
- `eval_harness.py`：统一口径（completion-only PPL），避免 prompt 段污染指标。
- Step 16 的 50 个模板任务规模有限，报告里必须带 CI，禁止只报点估计。

## 参考

- An Introduction to the Bootstrap (Efron & Tibshirani): <https://link.springer.com/book/10.1007/978-1-4899-4541-9>
- Speech and Language Processing, 3rd ed. (Jurafsky & Martin，困惑度章节): <https://web.stanford.edu/~jurafsky/slp3/>
- Stanford CS229（统计估计与重采样）: <https://web.stanford.edu/class/cs229/>
