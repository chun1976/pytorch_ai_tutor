# MoE 路由：softmax、top-k、容量与负载均衡

- 代码锚点: `step18/moe.py`, `step18/model_moe.py`, `step18/train_compare.py`
- 图: `../figures/19-moe-routing.png`

## 原理

每个 token 由一个**门控**在 `E` 个专家上分配权重：

```
g(x) = softmax(W_g x / T)
y    = Σ_{e ∈ TopK(g)} g_e(x) · Expert_e(x)
```

top-k 让每个 token 只激活少数专家，于是**总参数变大、单 token 计算量基本不变**。

专家容量：

```
capacity = ceil(tokens_per_batch × top_k / E × capacity_factor)
```

超出容量的 token 被丢弃（或走残差），容量系数是"负载不均时的安全垫"。

负载均衡辅助损失（Switch Transformer 形式）：

```
L_aux = E · Σ_e f_e · P_e
```

`f_e` 是分到专家 e 的 token 比例，`P_e` 是门控概率均值。两者都均匀时取最小值 1。

## 推导（要点）

- `L_aux` 的不动点：当 `f_e = P_e = 1/E` 时取最小值——所以最小化它在**鼓励路由概率与实际分配一致且均匀**。
- 温度 `T→0` 时门控变 one-hot（更省算力、更易塌缩）；`T` 大则接近均匀（更稳、但专家专业化弱）。

## 几何

左图：同一组 logits 下，温度改变门控分布——低温柔软地"接近 one-hot"，高温趋向均匀。
右图：偏斜的路由分布（Dirichlet 先验）下，各专家承担的 token 比例；`aux>0` 把负载推回均匀。

## 应用

- `moe.py`：Router / Expert / aux loss / capacity / `MoEStats`。
- `train_compare.py`：与 dense 在**同等激活参数**下对比（Step 18 结论：13–19 t/p 区间 MoE 优 0.014–0.035 nats，小数据下更差）。

## 参考

- Switch Transformers: <https://arxiv.org/abs/2101.03961>
- Outrageously Large Neural Networks (Sparsely-Gated MoE): <https://arxiv.org/abs/1701.06538>
- Stanford CS231n（模型容量与正则化视角）: <https://cs231n.stanford.edu/>
