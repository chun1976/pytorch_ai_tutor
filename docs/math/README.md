# 数学知识图谱

覆盖项目里出现的数学：**原理 → 推导 → 几何 → 应用（代码锚点）→ 参考**。
每篇文档由 `mathviz/check.py` 校验结构、图与外部来源，缺项即失败。

| 主题 | 文档 | 图 |
|---|---|---|
| 计算图 / FLOPs / 显存 | [02-compute-and-memory](02-compute-and-memory.md) | 13 |
| 缩放律与拟合偏差 | [10-scaling-law](10-scaling-law.md) | 24 |
| 偏好建模与 DPO | [13-bradley-terry-dpo](13-bradley-terry-dpo.md) | 17 |
| 策略梯度 / GAE / KL | [14-policy-gradient-gae](14-policy-gradient-gae.md) | 18 |
| 量化误差与 SNR | [15-quantisation-error](15-quantisation-error.md) | 21 |
| Bootstrap CI / PPL↔BPC | [16-bootstrap-ppl](16-bootstrap-ppl.md) | 25 |
| KV cache 复杂度 | [17-kv-cache](17-kv-cache.md) | 22 |
| MoE 路由与负载均衡 | [18-moe-routing](18-moe-routing.md) | 19 |
| RoPE 频率与旋转 | [19-rope-frequencies](19-rope-frequencies.md) | 23 |
| InfoNCE 与温度 | [20-infonce-temperature](20-infonce-temperature.md) | 26 |
| BM25 与 RRF | [21-bm25-rrf](21-bm25-rrf.md) | 27 |
| MDP / 折扣 / 记忆衰减 | [22-mdp-memory-decay](22-mdp-memory-decay.md) | 20 |

## 已有图（未成文）

Step 01–09/11/12 的数学视角已嵌入各步文档，图在 `../figures/`（01–16），汇总见
[数学可视化总览](../guides/math-visualizations.md)。

## 规则

- 每个主题至少 1 个**真实存在**的代码锚点；
- 至少 2 条外部来源（教材 / 大学课程 / 原始论文），链接必须可访问；
- 图由 `mathviz/plots.py` 生成，不手工粘贴；
- 允许写"未验证/示意"，不允许把示意当定理。
