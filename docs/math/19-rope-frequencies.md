# RoPE：把位置编码成旋转角

- 代码锚点: `step19/rope_ext.py`, `step19/compare_rope.py`
- 图: `../figures/23-rope-frequencies.png`

## 原理

对每一对维度 `(2i, 2i+1)`，按位置 `m` 旋转角度 `m·θ_i`：

```
θ_i = base^(−2i/d),   base = 10000
R(m) = [[cos mθ, −sin mθ], [sin mθ, cos mθ]]
```

旋转后的内积只依赖**相对位置** `m−n`：

```
⟨R(m)q, R(n)k⟩ = ⟨q, R(n−m)k⟩
```

## 推导（要点）

- 旋转矩阵是正交阵：`R(m)ᵀR(n) = R(n−m)`，所以绝对位置在点积中抵消，只剩相对位移。
- 每一维对的"波长"是 `2π/θ_i`：高频维（小 i）波长几个 token，低频维可达上万 token。
- 外推问题就出在这里：训练窗口外的相对位移让低频维转出未见过的相位，PI（位置插值）把
  `m` 压缩回训练范围，NTK/YaRN 改的是频率分布本身。

## 几何

左图：64 维、base=10000 的波长阶梯，跨越 5 个数量级（log 轴）。
右图：三个频率下 `cos(Δ·θ)` 随相对距离的变化——高频每 ~6 个位置回到同相（分辨近距离），
中频周期约 628，最低频在 128 的长度里几乎不变（编码粗粒度顺序，也是外推失效的来源）。

## 应用

- `rope_ext.py`：raw / PI / NTK / YaRN 四种频率表，支持 buffer 重建。
- `compare_rope.py`：固定权重只换频率表；Step 19 实测 2k +8–9.4pp、4k +26–36pp，
  PI 在训练窗内最多回退 −25pp。

## 参考

- RoFormer: Enhanced Transformer with Rotary Position Embedding: <https://arxiv.org/abs/2104.09864>
- YaRN: Efficient Context Window Extension of Large Language Models: <https://arxiv.org/abs/2309.00071>
- Stanford CS224N（位置编码）: <https://web.stanford.edu/class/cs224n/>
