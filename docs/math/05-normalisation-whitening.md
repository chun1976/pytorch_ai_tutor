# 归一化：白化与长上下文的显存代价

- 代码锚点: `step05/model_step5.py`, `step05/train_step5.py`
- 图: `../figures/06-normalization-whitening.png`

- 附加图: `../figures/11-attention-memory.png`

## 原理

BatchNorm（跨样本、逐通道）与 LayerNorm（逐样本、跨特征）都在做同一件事：

```
x̂ = (x − μ) / σ,     y = γ·x̂ + β
```

FlashAttention 的在线 softmax 则把 `O(n²)` 的注意力矩阵换成 `O(n·d)` 的累加状态。

## 推导（要点）

- 标准化把每个维度的分布拉成零均值单位方差；对二维点云的效果是把椭圆变成各向同性的圆。
- BN 的 `μ,σ` 依赖 batch，batch 小则估计噪声大；LN 不跨样本，因而适合序列模型。
- 在线 softmax 用"运行最大值 + 运行和"增量更新，数学上等价于一次性 softmax，但不需要物化矩阵。

## 几何

图 06：左图是平移且相关的点云（椭圆），右图是白化后的圆——协方差接近单位阵。
图 11（同章图片）：log-log 上朴素注意力显存斜率 2、在线实现斜率 1。

## 应用

- `model_step5.py`：残差 + 归一化的组合；`train_step5.py`：训练与消融。
- 长上下文（Step 17）里，这条 `O(n²)→O(n)` 的显存差异直接决定能否把 8k 放进 16GB 卡。

## 参考

- Batch Normalization: <https://arxiv.org/abs/1502.03167>
- Layer Normalization: <https://arxiv.org/abs/1607.06450>
- Stanford CS231n（归一化层）: <https://cs231n.stanford.edu/>
