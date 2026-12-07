# 数学可视化总览

本页是**图的索引**；原理、推导与代码锚点在 `docs/math/`。
所有图由 `mathviz/plots.py` 生成，固定种子，可复现：

```bash
python mathviz/plots.py            # 全部
python mathviz/plots.py --only conv
python mathviz/check.py            # 结构校验（22 篇主题）
```

## 图目录

| # | 文件 | 主题 | 文档 |
|---|---|---|---|
| 01 | `01-landscape-optimizers.png` | 三种优化器的轨迹 | [06](../math/06-optimisation-and-gradcheck.md) |
| 02 | `02-attention-and-rope.png` | 温度与 RoPE 旋转 | [03](../math/03-attention-geometry.md) |
| 03 | `03-low-rank-lora.png` | 奇异值谱与秩误差 | [11](../math/11-lora-low-rank.md) |
| 04 | `04-entropy-temperature.png` | 熵、交叉熵与温度 | [12](../math/12-entropy-temperature.md) |
| 05 | `05-convolution-geometry.png` | 卷积=微分算子 | [04](../math/04-convolution-geometry.md) |
| 06 | `06-normalization-whitening.png` | 白化前后点云 | [05](../math/05-normalisation-whitening.md) |
| 07 | `07-attention-entropy.png` | 1/√d 与熵崩塌 | [03](../math/03-attention-geometry.md) |
| 08 | `08-ddp-scaling.png` | 通信代价与加速比 | [07](../math/07-ddp-scaling.md) |
| 09 | `09-corpus-zipf-minhash.png` | Zipf 与 MinHash | [09](../math/09-corpus-statistics.md) |
| 10 | `10-mlp-decision-boundary.png` | 圆环决策边界 | [01](../math/01-mlp-decision-boundary.md) |
| 11 | `11-attention-memory.png` | 注意力显存 O(n²)→O(n) | [05](../math/05-normalisation-whitening.md) |
| 12 | `12-token-lengths.png` | token 长度分布 | [09](../math/09-corpus-statistics.md) |
| 13 | `13-memory-budget.png` | 训练显存四项账本 | [02](../math/02-compute-and-memory.md) |
| 14 | `14-gradient-check.png` | 有限差分校验 | [06](../math/06-optimisation-and-gradcheck.md) |
| 15 | `15-fp16-range.png` | fp16/bf16 表示范围 | [08](../math/08-memory-and-dtype.md) |
| 16 | `16-batch-memory.png` | batch→激活显存实测 | [08](../math/08-memory-and-dtype.md) |
| 17 | `17-bradley-terry-dpo.png` | BT 概率与 DPO 损失 | [13](../math/13-bradley-terry-dpo.md) |
| 18 | `18-gae-lambda.png` | GAE 的 λ 与信用分配 | [14](../math/14-policy-gradient-gae.md) |
| 19 | `19-moe-routing.png` | 路由温度与负载均衡 | [18](../math/18-moe-routing.md) |
| 20 | `20-discount-decay.png` | 折扣与记忆衰减 | [22](../math/22-mdp-memory-decay.md) |
| 21 | `21-quantisation-error.png` | 舍入误差与 SNR | [15](../math/15-quantisation-error.md) |
| 22 | `22-kv-cache-cost.png` | KV 显存与单步代价 | [17](../math/17-kv-cache.md) |
| 23 | `23-rope-frequencies.png` | RoPE 频率阶梯 | [19](../math/19-rope-frequencies.md) |
| 24 | `24-scaling-law-fit.png` | 幂律拟合的系统偏差 | [10](../math/10-scaling-law.md) |
| 25 | `25-bootstrap-ci.png` | Bootstrap CI 与覆盖率 | [16](../math/16-bootstrap-ppl.md) |
| 26 | `26-infonce-temperature.png` | InfoNCE 与温度 | [20](../math/20-infonce-temperature.md) |
| 27 | `27-bm25-rrf.png` | BM25 饱和与 RRF | [21](../math/21-bm25-rrf.md) |

## 值得保留的物理/化学类比（并标明边界）

| 类比 | 数学依据 | 用在哪里 | 失效条件 |
|---|---|---|---|
| 损失 = 势能，训练 = 沿势能面下滑 | 梯度流 | 优化器直觉 | 高维非凸、mini-batch 噪声下没有"势能面" |
| softmax = 玻尔兹曼分布，温度 = kT | `p_i ∝ exp(z_i/T)` | 蒸馏温度、采样 | 分布不是平衡态，温度只是缩放 logits |
| 退火 = 学习率/温度衰减 | 模拟退火 | 调度器设计 | 没有理论保证收敛到全局最优 |
| 熵 = 混乱度 | 香农熵 | 数据多样性、标签噪声 | 热力学熵与信息熵量纲不同，只能类比 |

> 原则：类比只用于**建立直觉**，不能当作推导依据。凡是类比进入结论的地方，必须补一个可测的数字。
