# LoRA：低秩近似的几何

- 代码锚点: `step11/model.py`, `step11/sft_lora.py`
- 图: `../figures/03-low-rank-lora.png`

## 原理

对权重做奇异值分解 `W = UΣVᵀ`；若奇异值快速衰减，则

```
W ≈ U_r Σ_r V_rᵀ,     W' = W + BA,  A∈R^{r×d}, B∈R^{d×r}
```

LoRA 冻结 `W`，只训练 `B`、`A`，可训练参数从 `d²` 降到 `2dr`。

## 推导（要点）

- Eckart–Young 定理：秩 `r` 最优逼近就是截断 SVD，误差为被丢弃奇异值的平方和。
- 若权重更新 `ΔW` 本身是低秩的（微调通常如此），则 `BA` 能表达它而无需全量参数。
- 缩放因子 `α/r` 控制注入强度；`r` 与 `α` 一起决定"改动幅度"，不是独立旋钮。

## 几何

图 03：左图奇异值在 log 轴上的衰减（合成谱，ratio=1000/192 维），右图 rank-r 重构的相对误差。
按这套构造实算：r=8 时误差仍有 **75%**，r=32 才降到约 **31%**——误差单调下降，但"r=8 就够"在这条谱上并不成立。真实权重谱的形状决定拐点，不能外推。

## 应用

- `model.py`：`LoRALinear`；`sft_lora.py`：SFT + LoRA 训练入口（Step 11：4.3M 参数，0.57% 可训练）。
- 量化版本见 Step 15 的 QLoRA（NF4 + LoRA）。

## 参考

- LoRA: Low-Rank Adaptation of Large Language Models: <https://arxiv.org/abs/2106.09685>
- MIT OCW 18.06 Linear Algebra (SVD): <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>
- Stanford CS229（矩阵分解）: <https://web.stanford.edu/class/cs229/>
