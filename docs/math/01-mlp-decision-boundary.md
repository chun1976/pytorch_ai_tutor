# MLP：线性层 + 非线性 = 弯曲决策边界

- 代码锚点: `step01/mlp.py`, `step01/mlp_tutorial.py`
- 图: `../figures/10-mlp-decision-boundary.png`

## 原理

两层网络 `y = W₂·σ(W₁x + b₁) + b₂`。若 `σ` 是恒等映射，两层线性仍等价于一层；
非线性把输入空间折叠，决策边界才可以弯曲。

## 推导（要点）

- 单个隐藏单元 `σ(w·x + b)` 的等值面是超平面，`σ` 把半空间映射到 (0,1)。
- 多个隐藏单元的组合是"若干超平面的加权投票"，其水平集可以闭合成曲线。
- 因此"内圈 vs 外圈"这类线性不可分数据，需要至少一个隐藏层 + 非线性激活。

## 几何

图：内圈与外圈两类点，网络学出的决策边界是一个闭合环——两个线性层本身画不出圆，
是激活函数之间的复合把边界弯折出来的。

## 应用

- `mlp.py` 的两层 MLP（MNIST）；`mlp_tutorial.py` 的分步实现。
- 边界形状解释了为什么"加一层"比"加宽度"更能改变表达能力。

## 参考

- Deep Learning (Goodfellow et al.), 第 6 章: <https://www.deeplearningbook.org/>
- Stanford CS231n（神经网络与激活函数）: <https://cs231n.stanford.edu/>
- 3Blue1Brown: But what is a neural network?: <https://www.3blue1brown.com/topics/neural-networks>
