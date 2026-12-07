# 缩放律：幂律、不可约项与拟合偏差

- 代码锚点: `step10/fit_scaling_law.py`, `step10/scaling_laws_lm.py`
- 图: `../figures/24-scaling-law-fit.png`

## 原理

损失随数据/参数量呈幂律下降，并带一个不可约的下界：

```
L(D) = L∞ + a · D^(−α)
```

取对数后，若 `L∞` 可忽略，log-log 上是直线，斜率就是 `−α`；这正是"直线外推"的依据。

Chinchilla 的结论把这条关系变成算力分配规则：给定算力 `C`，最优参数与数据同时按 `C^0.5` 增长
（约 20 tokens/参数）。

## 推导（要点）

- 对 `L(D) = aD^(−α)` 取对数：`log L = log a − α log D`，线性回归即可估 `α`。
- 有了不可约项，直线在高 `D` 端向下弯；忽略它会让 `α` 被低估、外推过于乐观。
- 拟合的是**损失**，不是"能力"：下游任务可能出现相变，不能线性外推。

## 几何

左图（合成数据，参数已知）：log-log 上先是直线，接近 `L∞` 时压平。
右图：忽略 `L∞` 的朴素拟合，残差随规模**系统漂移**——这不是噪声，是模型设定错误。

## 应用

- `scaling_laws.py`：MNIST 代理实验（9 个配置），验证"幂律在小型任务上也成立"。
- `scaling_laws_lm.py`：语言模型 token 规模扫描；`fit_scaling_law.py`：拟合与算力最优外推。
- 课程里明确标注：拟合优度高 ≠ 外推可信；需要用留出的最大规模点检验。

## 参考

- Scaling Laws for Neural Language Models: <https://arxiv.org/abs/2001.08361>
- Training Compute-Optimal Large Language Models (Chinchilla): <https://arxiv.org/abs/2203.15556>
- Stanford CS224N（语言模型评估）: <https://web.stanford.edu/class/cs224n/>
