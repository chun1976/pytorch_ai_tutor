# 数学知识图谱

覆盖项目里出现的数学：**原理 → 推导 → 几何 → 应用（代码锚点）→ 参考**。
每篇文档由 `mathviz/check.py` 校验结构、图与外部来源，缺项即失败。

| Step | 主题 | 文档 | 图 |
|---|---|---|---|
| 01 | MLP 与决策边界 | [01-mlp-decision-boundary](01-mlp-decision-boundary.md) | 10 |
| 02 | 计算图 / FLOPs / 显存 | [02-compute-and-memory](02-compute-and-memory.md) | 13 |
| 03 | 注意力几何 / 1√d / RoPE | [03-attention-geometry](03-attention-geometry.md) | 02 |
| 04 | 卷积=微分算子 | [04-convolution-geometry](04-convolution-geometry.md) | 05 |
| 05 | 归一化白化 / 在线 softmax | [05-normalisation-whitening](05-normalisation-whitening.md) | 06 |
| 06 | 优化器 / 梯度校验 | [06-optimisation-and-gradcheck](06-optimisation-and-gradcheck.md) | 01 |
| 07 | DDP 通信与加速比 | [07-ddp-scaling](07-ddp-scaling.md) | 08 |
| 08 | 混合精度与显存账本 | [08-memory-and-dtype](08-memory-and-dtype.md) | 13 |
| 09 | Zipf / 长度分布 / MinHash | [09-corpus-statistics](09-corpus-statistics.md) | 09 |
| 10 | 缩放律与拟合偏差 | [10-scaling-law](10-scaling-law.md) | 24 |
| 11 | LoRA 低秩 | [11-lora-low-rank](11-lora-low-rank.md) | 03 |
| 12 | 熵 / 温度 / 交叉熵 | [12-entropy-temperature](12-entropy-temperature.md) | 04 |
| 13 | Bradley–Terry / DPO | [13-bradley-terry-dpo](13-bradley-terry-dpo.md) | 17 |
| 14 | 策略梯度 / GAE | [14-policy-gradient-gae](14-policy-gradient-gae.md) | 18 |
| 15 | 量化误差与 SNR | [15-quantisation-error](15-quantisation-error.md) | 21 |
| 16 | Bootstrap CI / PPL↔BPC | [16-bootstrap-ppl](16-bootstrap-ppl.md) | 25 |
| 17 | KV cache 复杂度 | [17-kv-cache](17-kv-cache.md) | 22 |
| 18 | MoE 路由与负载 | [18-moe-routing](18-moe-routing.md) | 19 |
| 19 | RoPE 频率 | [19-rope-frequencies](19-rope-frequencies.md) | 23 |
| 20 | InfoNCE 与温度 | [20-infonce-temperature](20-infonce-temperature.md) | 26 |
| 21 | BM25 / RRF | [21-bm25-rrf](21-bm25-rrf.md) | 27 |
| 22 | MDP / 折扣 / 记忆衰减 | [22-mdp-memory-decay](22-mdp-memory-decay.md) | 20 |

各 step 目录里的"数学视角"小节只保留指针，正文统一在这里维护。
图全部由 `mathviz/plots.py` 生成，汇总见 [数学可视化总览](../guides/math-visualizations.md)。

## 规则

- 每个主题至少 1 个**真实存在**的代码锚点；
- 至少 2 条外部来源（教材 / 大学课程 / 原始论文），链接必须可访问；
- 图由 `mathviz/plots.py` 生成，不手工粘贴；
- 允许写"未验证/示意"，不允许把示意当定理。
