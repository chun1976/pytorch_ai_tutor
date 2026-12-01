# Step 18 教程：从零实现 Mixture of Experts

> 配套代码：`step18/`　｜　运行结果：`step18/results/moe.json`
> 前置：Step 12（GPT 结构与 SwiGLU）、Step 16（PPL/BPC 口径）

Dense 模型有一个隐藏假设：**每个 token 都值得用全部参数算一遍**。MoE 把这个假设拆开：
用 E 份专家提供更多"知识容量"，但每个 token 只激活 top-k 份，于是 FLOPs 不变、显存变贵。
本章把路由、容量、均衡、对比协议四件事全部实现，并用同一套数据与预算给出 dense/MoE 的对照。

---

## 1. 为什么 MoE 是"显存换算力"

| | dense | MoE（4 专家 / top-2） |
|---|---|---|
| 存储 | 1 份 FFN | 4 份 FFN |
| 单 token 计算 | 1 份 FFN | 2 份 FFN |
| 参数量 | 438,144 | 635,776 |
| 激活参数 | 438,144 | 439,168 |

MoE 用 1.45× 的显存，换来 1.45× 的"参数容量"，而每 token 的 FLOPs 与 dense 基本一致
（只多一个 1,024 参数的路由器）。所以 MoE 不是"更快的模型"，而是"同样算力下能装更多参数的模型"。

这也决定了对比协议：**必须对齐激活参数，而不是总参数**。用"同总参数"去比，会得到
"MoE 参数量一样但效果更差"的假结论。

---

## 2. 路由：token 怎么选专家

```python
logits = gate(x)                    # (N, E)
probs  = softmax(logits)            # (N, E)  —— aux loss 用
scores = logits + expert_bias       # 只影响选择
top_idx = scores.topk(k).indices    # (N, k)
weights = probs.gather(1, top_idx)  # (N, k)
weights = weights / weights.sum()   # 和为 1，混合专家输出用
```

三个容易写错的点：

1. **权重必须重新归一化**。top-2 的原始概率和 < 1，不归一化会让 MoE 分支整体变小，
   残差被稀释，训练变慢。测试里专门验证"两个相同专家不会把输出翻倍"。
2. **偏置只进选择、不进权重**。否则偏置会改变输出幅度，等于在主损失里偷偷加了一项。
3. **top-k 的索引互不相同**，所以一个 token 在同一专家上最多出现一次；这让后面的
   scatter 可以用 `index_add_` 而不用担心重复加。

---

## 3. 容量与 token dropping

每个专家的接纳上限：

```
capacity = ceil(capacity_factor · N · k / E)
```

`capacity_factor = 1.25` 意味着留 25% 余量。超出容量的分配被**丢弃**：

- 该 token 保留残差（`x = x + moe(norm(x))` 中的 `x`），但 MoE 分支贡献为 0；
- 不重新分配、不再归一化权重。

这是 GShard 的语义。真实系统还会做 batch priority（按路由置信度优先保留），
本章用"先到先得"，并在 `MoEStats` 里记录 `dropped` 与 `drop_rate`。

本规模下 drop 为 0（loss 3.4，路由不拥挤）；把 `capacity_factor` 调到 0.1 就能在测试里
稳定复现丢弃路径——**不要只看 happy path**。

---

## 4. 负载均衡：aux loss 与专家偏置

### 4.1 aux loss 的数值直觉

```
f_i = 分到专家 i 的槽位比例
P_i = 所有 token 对专家 i 的平均 gate 概率
aux = E · Σ f_i · P_i
```

- 完全均匀：`f_i = P_i = 1/E` → `aux = E · (1/E) = 1`
- 全部坍缩到一个专家：`f_0 = P_0 ≈ 1` → `aux ≈ E`

所以 `aux ∈ [1, E]`，最小化它就是把两个分布同时推向均匀。测试用这两个端点断言实现正确。
`aux` 乘权重后加进总损失：`loss = CE + aux_weight · aux`。

### 4.2 aux-loss-free 偏置

aux loss 是"软"约束：权重小了不起作用（本章 aux=0.01 时 max/min 仍在 1.6 左右），
权重大了又伤害主任务。DeepSeek-V3 用了更直接的办法：

```python
bias[e] += γ · sign(mean(counts) - counts[e])   # 每步训练后更新
```

偏置只加到选择分数上，不参与梯度。负载高的专家被压低、负载低的被抬高，
**主损失完全不受影响**。

本章两者都保留：`aux_weight` 控制软约束，`balance_bias` 控制硬修正。
实测（400 步，seed 0）：

| aux 权重 | 偏置步长 | max/min | val_loss |
|----------|----------|---------|----------|
| 0.01 | 0.01 | 1.60 | 3.382 |
| **0.03** | **0.02** | **1.40** | **3.421** |
| 0.05 | 0.03 | 1.51 | 3.525 |
| 0.10 | 0.01 | 1.33 | 3.587 |

读法：均衡与质量是权衡，不是"越均衡越好"。0.03/0.02 是本章默认值。

> 但上表只是 seed 0。换种子后：1.40 / 1.53 / 1.37（均值 1.43），单个种子会越过 1.5。
> 把偏置步长 γ 从 0.02 提到 0.05 也不能消掉方差（seed 0 反而 1.60、seed 2 则 1.28）。
> 结论：**种子方差是本规模下的固有现象，靠调参消不掉，只能用多种子报告**。
> 这也是"验收指标"与"单次实验"的区别——指标要能承受噪声，实验要报告噪声。

---

## 5. 实现走读

### 5.1 `moe.py`

- `Router`：`gate` 线性层 + softmax + top-k + 归一化；`expert_bias` 是 buffer，不进优化器。
- `load_balance_loss`：一次 `one_hot(top_idx).sum()` 得到 `f`，`probs.mean(0)` 得到 `P`。
- `Expert`：与 Step 12 `GatedSwiGLU` 完全同构（`w2(silu(w1 x) * w3 x)`），所以 dense/MoE
  的 FFN 计算可以逐项对齐。
- `MoEFFN.forward`：展平成 `(N, d)` → 路由 → 按专家循环取行、算专家、`index_add_` 加权回写。
- `MoEStats`：`expert_counts / capacity / dropped / aux_loss / balance_ratio / drop_rate`，
  一处结构体承担全部可观测性。

### 5.2 `model_moe.py`

`MoEGPT` 继承 Step 12 的 `GPT`，构造完成后把每个 `block.ff` 换成 `MoEFFN`：

```python
for block in self.blocks:
    block.ff = MoEFFN(config.d_model, n_experts=..., top_k=..., expert_hidden=...)
```

`forward` 走一遍父类得到 logits，再取各层 `last_aux` 求和：

```python
loss = CE + aux_weight * aux
```

`build_pair()` 是公平对比的关键：dense 的 `ffn_hidden = top_k * expert_hidden`，
两边 `activated_ffn_per_token` 必须相等，`param_report()` 把它打印出来供验收。

### 5.3 `train_compare.py`

- 语料复用 Step 12 的 `data/train.txt|val.txt` + `tokenizer.json`，不在本章重造数据。
- `PackedDataset` 把 token 流切成定长 chunk（与 Step 12 一致），batch 顺序由一个
  `torch.Generator` 生成，dense 与 MoE 消费**同一个序列**。
- `evaluate()` 除了 loss/PPL/BPC，还从 `routing_stats()` 汇总专家计数，
  算 `max/min` 与 drop rate —— 评估函数直接产出验收指标。

---

## 6. 结果怎么读

同一配置三个种子（400 步，batch 8，seq 128）：

| 模型 | seed 0 | seed 1 | seed 2 | 均值 |
|------|--------|--------|--------|------|
| dense | 3.4671 | 3.3260 | 3.3246 | 3.3726 |
| MoE | 3.4207 | 3.3627 | 3.3502 | 3.3779 |
| MoE 均衡 max/min | 1.40 | 1.53 | 1.37 | 1.43 |

- **质量差 +0.0053（+0.16%）**，完全在噪声内。seed 0 看起来 MoE 更优（-0.046），
  seed 1/2 则反过来——这正是只报一个种子的危险。
- 这个结果不是失败，而是理论预期：激活参数对齐后，每 token 的计算量相同，
  MoE 多出来的只有"存量容量"。容量要变成质量，需要更多数据/更多步数去填满它。
- BPC 与 PPL 同向变化（seed 0：5.004 → 4.937），说明不是分词器差异造成的假象。
- 专家计数（seed 0）`[1087, 1093, 1119, 797]`：最少的专家承担 18.5% 的槽位（理想 25%），
  在 1.5 的线内，但已经能看出路由偏好。

---

## 7. 测试清单

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python -m pytest ../tests/test_step18_moe.py -q
```

16 项，重点在"容易写错但不易察觉"的地方：

| 测点 | 防的是什么 bug |
|------|----------------|
| 权重和为 1 | 忘记归一化 → MoE 分支幅度偏小 |
| 两个相同专家混合 = 单份输出 | 重复计数 / scatter 加错 |
| aux 端点 1 与 E | 公式写反、f 与 P 混淆 |
| capacity 丢弃 | 容量逻辑只写了 happy path |
| 偏置不改权重 | 把 bias 混进 softmax 概率 |
| 激活 FFN 参数相等 | dense/MoE 对比条件不成立 |
| 路由器与专家都有梯度 | 路由被 `argmax` 截断成不可导 |
| batch 顺序确定 | 两条训练曲线喂了不同数据 |

---

## 8. 与真实系统的距离

本章实现了 MoE 的**数学与调度语义**，没有实现它的系统工程：

- 没有 expert parallelism（专家分布在不同 GPU，需要 all-to-all 通信）；
- 没有 grouped GEMM / scatter kernel，Python 循环在 E=4 时够用，E=64 时不可用；
- 没有 shared expert（DeepSeek-MoE）、没有专家卸载（offload）与容错；
- 推理侧没有 batch 级路由缓存与容量规划。

这些正是 vLLM / DeepSpeed-MoE / Megatron 在做的事。理解了本章的四个量
（routing、capacity、drop、balance），再读那些系统就不会被工程细节淹没。

---

## 9. 思考题

1. **容量换质量**：`capacity_factor` 从 1.25 提到 2.0，drop 一定下降，但显存和带宽会发生什么？
   在固定显存下，capacity 与 top-k 谁是更紧的约束？
2. **top-1 还是 top-2**：把 `top_k=1` 会省一半专家计算，专家数不变时质量损失多大？
   设计一个只改 `--top-k` 的对照实验，并预测均衡度会变好还是变差。
3. **路由坍缩的诊断**：如果 aux 从 1.0 一路涨到 3.9 且 max/min 爆表，你会先看哪三个量？
   偏置、capacity 丢弃率、还是学习率？给出排查顺序与理由。
4. **专家特化**：取出 4 个专家各自 top-10 的输入 token（可用 hook 记录），
   它们是否学出了可解释的分工？如果看不出，说明是数据太小还是路由没有特化？
5. **推理调度**：MoE 服务化时，同一 batch 内不同 token 路由到不同专家，
   怎么把"每专家的 token 数"控制在 capacity 内？这和数据并行/专家并行分别有什么关系？
6. **和 Step 15 的组合**：MoE 的专家权重是量化收益最大的部分（存得多、每次只读 2 份），
   但路由对精度敏感。设计一个"专家权重量化、路由器保 fp16"的方案并估计收益。
