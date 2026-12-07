# 计算图、FLOPs 与显存账本

- 代码锚点: `step02/train.py`, `step02/utils.py`
- 图: `../figures/13-memory-budget.png`

## 原理

一次前向就是一次计算图遍历；训练还要反向。参数量 `N` 的 Transformer，
每 token 的训练计算量近似为：

```
FLOPs/token ≈ 6N        # 2N 前向 + 4N 反向
```

显存由四部分组成（与图 13 对应）：

```
weights 2N(bf16) + grads 2N + Adam 8N(fp32) + activations ≈ k·B·T·d·L
```

## 推导（要点）

- 前向每个参数参与一次乘加（≈2 FLOPs），反向对权重和输入各算一次梯度（≈4 FLOPs），合计 6N。
- 激活随 batch 与序列长度**线性**增长；权重与优化器状态与 batch 无关。
- 因此"batch 翻倍"先撞激活墙，"模型翻倍"先撞优化器状态墙——调参顺序不同。

## 几何

图 13 的堆叠柱：小模型里权重占一半；到 1B 量级，Adam 状态与激活成为主项。
图 16（Step 08）是实测：同一个小 Transformer，峰值 RSS 随 batch 呈直线（22.8 MB/样本）。

## 应用

- `step02/train.py`：训练循环与 `Trainer`；`utils.py`：checkpoint 与日志。
- 估算新模型时先用 6N 与上述四项做纸面预算，再决定是否上梯度累积/检查点。

## 参考

- Scaling Laws for Neural Language Models: <https://arxiv.org/abs/2001.08361>
- Deep Learning (Goodfellow et al.): <https://www.deeplearningbook.org/>
- Stanford CS231n（计算图与反向传播）: <https://cs231n.stanford.edu/>
