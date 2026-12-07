# 量化：舍入误差、步长与信噪比

- 代码锚点: `step15/quant_utils.py`, `step15/quantize_ptq.py`
- 图: `../figures/21-quantisation-error.png`

## 原理

对称均匀量化把浮点映射到 `b` 位整数网格：

```
s = max|w| / (2^{b-1} − 1)          # 步长
q = clip(round(w / s), −2^{b-1}, 2^{b-1}−1)
ŵ = q · s
```

反量化误差均匀分布在 `[−s/2, s/2]`，方差为 `s²/12`，于是

```
SNR ≈ 10·log10(σ_w² / (s²/12))  →  每多 1 bit 约 +6 dB
```

## 推导（要点）

- 量化噪声功率 `s²/12`；信号功率 `σ_w²`；二者比值取对数即 SNR。
- 位宽每 +1，`s` 减半，噪声功率降为 1/4 → +6.02 dB。
- 这不是"免费"的：per-channel 缩放只降低 `max|w|` 的浪费，不改变每 bit 6 dB 的规律。

## 几何

左图：int8 下的舍入误差直方图，边界正好是 `±s/2`（图中最大值与步长一致）。
右图：SNR 随位宽线性上升（dB 轴），斜率 ≈6 dB/bit；按 `s=1/127` 计算，int8 ≈ **53 dB**，int4 ≈ **29 dB**（与图中曲线一致）。

## 应用

- `quant_utils.py`：`QuantLinear`、per-channel 缩放、`model_size_mb`。
- `quantize_ptq.py`：真实 int8 存储；Step 15 实测 PPL 从 187.89 → 187.87（Δ−0.02），压缩 3.94x。
- 与 Step 23 的 `quant_gpt.py` 共用同一套工具，说明"量化层与模型实现解耦"。

## 参考

- Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference: <https://arxiv.org/abs/1712.05877>
- GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers: <https://arxiv.org/abs/2210.17323>
- Stanford CS231n（数值精度与实现）: <https://cs231n.stanford.edu/>
