# 优化器与梯度校验

- 代码锚点: `step06/core_mechanics.py`, `step06/train.py`
- 图: `../figures/01-landscape-optimizers.png`

- 附加图: `../figures/14-gradient-check.png`

## 原理

- SGD：`θ ← θ − η∇L`
- 动量：`v ← βv + ∇L, θ ← θ − ηv`
- Adam：一阶矩 `m`、二阶矩 `v`，逐坐标缩放 `η·m̂/(√v̂+ε)`

梯度校验用中心差分近似导数：

```
g_num = [L(θ+ε) − L(θ−ε)] / (2ε)
```

## 推导（要点）

- 中心差分的截断误差 `O(ε²)`、舍入误差 `O(δ/ε)`（`δ` 为浮点精度），两者相加在 `ε≈√δ` 处最小。
- 双精度下最优 `ε` 约 `1e-5`；单精度约 `1e-3`。图 14 的 U 形曲线就是这两项的竞争。
- Adam 的逐坐标缩放使不同曲率方向的步长被归一化，因此在细长峡谷里比 SGD 更稳。

## 几何

图 01：Rosenbrock 峡谷中，SGD 横向震荡、动量压震、Adam 沿谷底推进。
图 14：梯度校验的相对误差随 `ε` 呈 U 形，最小点即数值上可信的差分步长。

## 应用

- `core_mechanics.py`：优化器与反传的最小实现；`train.py`：学习率调度。
- 手写新算子时先用中心差分校验，再接入训练（成本低，能挡住符号错误）。

## 参考

- Deep Learning (Goodfellow et al.), 第 8 章: <https://www.deeplearningbook.org/>
- Stanford CS231n（优化器与反向传播）: <https://cs231n.stanford.edu/>
- Adam: A Method for Stochastic Optimization: <https://arxiv.org/abs/1412.6980>
