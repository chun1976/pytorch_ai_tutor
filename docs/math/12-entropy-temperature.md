# 熵、温度与交叉熵

- 代码锚点: `step12/model.py`, `step12/train_pretrain.py`
- 图: `../figures/04-entropy-temperature.png`

## 原理

```
H(p) = −Σ p log p            # 不确定性
CE   = −log p_true           # 对真值的惩罚
PPL  = exp(CE)               # 每 token 的平均困惑度
```

温度缩放 `p_i ∝ exp(z_i/T)`：`T` 越大分布越平、熵越高。

## 推导（要点）

- `CE = H(p, q)`，当 `q=p` 时等于 `H(p)`，所以 CE 的下界是数据本身的熵。
- `∂CE/∂z = p − onehot`：这是 softmax + CE 梯度形式干净的原因，也是 z-loss 要压制 `log Z` 的动机。
- `p_true→0` 时 `−log p → ∞`，训练早期 loss 很大是数学必然，不是 bug。

## 几何

图 04：左图温度升高时熵上升、最大概率下降；右图 `−log p` 的双曲线在 `p→0` 处发散。

## 应用

- `train_pretrain.py`：CE + z-loss（抑制 logits 漂移）；采样温度控制多样性。
- 评估口径：PPL 跨分词器不可比，需换算 BPC（见 `16-bootstrap-ppl`）。

## 参考

- Speech and Language Processing, 3rd ed. (Jurafsky & Martin): <https://web.stanford.edu/~jurafsky/slp3/>
- Deep Learning (Goodfellow et al.), 第 3 章（信息论）: <https://www.deeplearningbook.org/>
- Stanford CS229（最大似然与交叉熵）: <https://web.stanford.edu/class/cs229/>
