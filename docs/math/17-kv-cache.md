# KV cache：线性显存换线性解码

- 代码锚点: `step17/kv_cache.py`, `step17/gqa_infer.py`
- 图: `../figures/22-kv-cache-cost.png`

## 原理

自回归解码第 `t` 步只需新 token 的 query，但需要历史所有 key/value：

```
KV 显存 = 2 · L · H · d · T · batch · bytes
```

有缓存时，解码一步的注意力代价是 `O(T·d)`；没有缓存则每步重算历史，代价 `O(T²·d)`。

## 推导（要点）

- 缓存保存每层每头的 `K`、`V`，共 `2·L·H·d` 个标量/token；乘上序列长度与 batch。
- GQA 把 `H_kv < H`，显存按 `H_kv/H` 缩小（Step 17 的 1:0.25:0.125）。
- 时间侧：无缓存每步重算整个前缀 → 总代价 `Σ_t O(t²) = O(T³)`；有缓存为 `O(T²)` 总量、单步 `O(T)`。

## 几何

左图：KV 显存随上下文**线性**增长（log-log 斜率 1）。8192 上下文、4 层 8 头 d=64 约 64 MB；
层数/头数翻倍则同比例翻倍。
右图：**单步**解码代价的归一化曲线——无缓存每步重算前缀，呈二次（斜率 2）；
有缓存每步只对新 query 做注意力，呈线性（斜率 1）。累计到 T 步，差距从 O(T³) 对 O(T²)。

## 应用

- `kv_cache.py`：增量解码，与无缓存结果的等价性实测 2.4e-06。
- `gqa_infer.py`：MHA/GQA/MQA 的缓存大小与解码代价对比。
- 长上下文场景下，缓存的显存是硬约束，PagedAttention（Step 17 模拟）解决的是碎片与复用。

## 参考

- Efficiently Scaling Transformer Inference: <https://arxiv.org/abs/2211.05102>
- vLLM / PagedAttention: <https://arxiv.org/abs/2309.06180>
- Stanford CS224N（注意力与推理）: <https://web.stanford.edu/class/cs224n/>
