# 混合精度与显存账本

- 代码锚点: `step08/train-amp.py`, `step08/train-fsdp.py`
- 图: `../figures/13-memory-budget.png`

- 附加图: `../figures/15-fp16-range.png`, `../figures/16-batch-memory.png`

## 原理

训练显存四项：权重、梯度、优化器状态、激活。

```
weights 2N (bf16) + grads 2N + Adam 8N (fp32) + activations ≈ k·B·T·d·L
```

混合精度用 bf16/fp16 存权重与激活，fp32 保留优化器状态；fp16 需要 loss scaling，
bf16 不需要（指数位与 fp32 相同）。

## 推导（要点）

- fp16 最大正规数 65504，最小正规数 6.1e-5：梯度小于 6e-8 直接下溢为 0，所以要先放大 loss。
- bf16 尾数只有 7 位（相对误差约 0.4%），但范围与 fp32 相同，因此不需要 scaling。
- FSDP/ZeRO 分片的是前三项；激活由梯度检查点换——两者解决的不是同一个瓶颈。

## 几何

图 13：堆叠柱显示到 1B 参数时 Adam 状态与激活成为主项。
图 15（Step 08 章节）：三种浮点的可表示范围与典型权重分布。
图 16：实测激活随 batch 线性增长（22.8 MB/样本）。

## 应用

- `train-amp.py`：autocast + GradScaler；`train-fsdp.py`：分片与混合精度组合。
- 调参顺序：先看账本确定瓶颈（权重/激活），再决定 FSDP 还是检查点。

## 参考

- Mixed Precision Training: <https://arxiv.org/abs/1710.03740>
- ZeRO: Memory Optimizations Toward Training Trillion Parameter Models: <https://arxiv.org/abs/1910.02054>
- Stanford CS231n（数值精度）: <https://cs231n.stanford.edu/>
