# 注意力：内积是相似度，1/√d 是方差归一，RoPE 是旋转

- 代码锚点: `step03/model.py`, `step03/train_transformer.py`
- 图: `../figures/02-attention-and-rope.png`

- 附加图: `../figures/07-attention-entropy.png`

## 原理

```
Attention(Q,K,V) = softmax(QKᵀ / √d) V
```

`q·k` 是相似度；除以 `√d` 不是技巧，而是把 logits 的方差拉回常数：

```
Var(q·k) = d        （q,k 各分量独立、方差为 1 时）
```

## 推导（要点）

- 若不除 `√d`，维度越大 logits 越极端，softmax 退化成 one-hot，梯度趋近 0。
- 缩放后 logits 方差 ≈ 1，注意力熵随维度保持稳定（见图 07）。
- 温度 `T` 是同一件事的另一个旋钮：`softmax(q·k/(√d·T))`，控制分布锐度。

## 几何

图 02：左图固定 key、只改温度，分布从 one-hot 变均匀；右图是 RoPE，位置变成旋转角。
图 07（Step 05/03 章节）：不缩放时注意力熵随 `d` 崩塌，缩放后稳定——这是 `1/√d` 的可视证据。

## 应用

- `model.py`：多头注意力；`train_transformer.py`：ViT 训练入口。
- 后续 Step 12 的 GQA、Step 19 的 RoPE 扩展都建立在这套几何之上。

## 参考

- Attention Is All You Need: <https://arxiv.org/abs/1706.03762>
- An Image is Worth 16x16 Words (ViT): <https://arxiv.org/abs/2010.11929>
- Stanford CS224N（注意力机制）: <https://web.stanford.edu/class/cs224n/>
