# Bradley–Terry 偏好模型与 DPO

- 代码锚点: `step13/train_rm.py`, `step13/dpo_train.py`
- 图: `../figures/17-bradley-terry-dpo.png`

## 原理

两个回答的比较被建模成**分数差**的 sigmoid：

```
P(i ≻ j | r) = σ(r_i − r_j) = 1 / (1 + e^{−(r_i−r_j)})
```

奖励模型就是学一个 `r(x)`，让人类偏好的对数似然最大：

```
L_RM = −E_{(w,l)} [ log σ(r_w − r_l) ]
```

DPO 跳过显式奖励，把最优策略写成 `π* ∝ π_ref · exp(r/β)`，反解出
`r = β log(π/π_ref)`，代回上式得到只依赖策略的损失：

```
L_DPO = −log σ( β · [ log(π_θ(w)/π_ref(w)) − log(π_θ(l)/π_ref(l)) ] )
```

## 推导（三步）

1. 设偏好由潜变量分数决定，`P(w≻l)=σ(r_w−r_l)`。
2. KL 约束下的最优策略有闭式解 `π*(y) = π_ref(y)·exp(r(y)/β)/Z`。
3. 对 `r` 反解并代入负对数似然，`Z` 在配对相减中抵消——这是 DPO 不需要奖励模型的原因。

## 几何

左图是 sigmoid：分数差为 0 时概率 0.5，±2 对应 0.88，±4 才到 0.98——饱和是渐进的。
右图是 `−log σ(βΔ)`：β 越大曲线越陡，**同样间隔的偏好差给出的梯度越大**；
当 `Δ` 很负（模型偏好被拒样本）时损失线性增长，梯度不会消失。

## 应用

- `train_rm.py`：BT 损失训练奖励模型，输出准确率（Step 13 实测 0.881）。
- `dpo_train.py`：直接用偏好对优化策略，`β` 控制允许偏离 `π_ref` 的幅度。

## 参考

- Direct Preference Optimization: <https://arxiv.org/abs/2305.18290>
- Deep Learning (Goodfellow et al., MIT Press): <https://www.deeplearningbook.org/>
- Stanford CS224N（对齐与偏好学习讲义）: <https://web.stanford.edu/class/cs224n/>
