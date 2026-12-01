# Step 18：Mixture of Experts（MoE）

> **状态**：✅ v1 已实现（top-k 路由 / capacity / 负载均衡 / dense 对照）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 18
> **依赖**：Step 12 的 GPT 结构与分词器/语料；Step 16 的评估口径（PPL/BPC）
> **运行设备**：CPU 可完整跑通（约 40s/次）；GPU（≥8GB）用于更大规模复现
> **教程**：[step-18-moe.md](step-18-moe.md)

---

## 1. 这一步解决什么

Dense Transformer 每生成一个 token 都要过完整个 FFN。MoE 把 FFN 换成 E 份"专家"，
每个 token 只走其中 top-k 份：**显存换算力**——总参数变多，但单 token 的 FLOPs 不变。

代价是三个新问题，本章逐个实现并用数字回答：

| 问题 | 本章产物 |
|------|----------|
| token 该去哪个专家 | `Router`（线性 gate + softmax + top-k + 权重归一） |
| 专家容量满了怎么办 | `capacity_factor` + token dropping（GShard 语义） |
| 路由会不会坍缩到少数专家 | aux loss + 专家偏置（aux-loss-free，DeepSeek-V3 思路） |

---

## 2. 目录与模块

```
step18/
├── moe.py            # Router / Expert / load_balance_loss / MoEFFN / MoEStats
├── model_moe.py      # MoEGPT（替换 Step 12 每个 block 的 FFN）+ 参数账目
├── train_compare.py  # dense vs MoE 同数据同预算训练与评估
├── results/moe.json  # 配置、参数账目、PPL/BPC、专家使用、验收结果
└── step-18-moe.md    # 中文教程
```

`advanced/moe/moe_layer.py` 是早期原型（单文件、无 capacity、无评估），本章是它的教学化重写。

---

## 3. 公平对比协议

MoE 的"参数量"有两个口径，混用会得出错误结论：

- **总参数**：所有专家都存下来（本例 635,776）
- **激活参数**：单个 token 实际参与计算的量（本例 439,168，其中 FFN 部分与 dense 完全相同）

对齐方式：dense FFN 隐层 = `top_k × expert_hidden` = `2 × 128 = 256`；
MoE 有 4 个 128 宽的专家，每 token 走 2 个 → **每 token FFN 参数 196,608，与 dense 一致**。
两者唯一差异是 MoE 多一个 1,024 参数的路由器，以及存量权重翻倍。

其余条件全部相同：同 tokenizer、同语料、同 batch 顺序（同一个 generator）、同 400 步、同 LR 调度。

---

## 4. 实测结果（CPU，400 步，batch 8，seq 128）

同一配置跑三个种子，报告分布而不是挑一个：

| 模型 | 总参数 | 激活参数 | seed 0 | seed 1 | seed 2 | 均值 |
|------|--------|----------|--------|--------|--------|------|
| dense | 438,144 | 438,144 | 3.4671 | 3.3260 | 3.3246 | 3.3726 |
| MoE（4 专家 / top-2） | 635,776 | 439,168 | 3.4207 | 3.3627 | 3.3502 | 3.3779 |

- **质量**：均值差 +0.0053（+0.16%），完全在噪声内。这正是"激活参数对齐"的预期结果——
  每 token 的计算量与 dense 相同，多出来的只是存量参数；小数据下没有可兑现的收益。
  不要用单个种子（seed 0 恰好 MoE 更优）去宣称 MoE 更好。
- **均衡**：max/min = 1.40 / 1.53 / 1.37，均值 1.43、中位数 1.40（目标 < 1.5）。
  单个种子会越过 1.5，所以验收按 3 seed 均值，并在结果文件里保留每个种子的分布。
- **token dropping**：三个种子均为 0%（capacity = 1.25 未触顶）。
- aux loss ≈ 2.06（均匀路由的理论下界是 1.0）。

均衡与 aux 权重的权衡（seed 0 单点扫描）：

| aux 权重 | 专家偏置步长 | max/min | MoE val_loss |
|----------|--------------|---------|--------------|
| 0.01 | 0.01 | 1.60 | 3.382 |
| **0.03** | **0.02** | **1.40** | **3.421** |
| 0.05 | 0.03 | 1.51 | 3.525 |
| 0.10 | 0.01 | 1.33 | 3.587 |

规律：aux 越大越均衡、但主任务越差。0.03/0.02 是本章默认值。

偏置步长本身不是万能旋钮：把 γ 从 0.02 提到 0.05，seed 0 从 1.40 变差到 1.60、seed 2 从 1.37
变好到 1.28。**均衡度的种子方差是本规模下的固有现象**，靠调 γ 消不掉，只能用多种子报告。

---

## 5. 运行方式

```bash
cd step18 && source ../.env/bin/activate
export CUDA_VISIBLE_DEVICES=""

# dense vs MoE（默认 400 步，约 40s）
python train_compare.py

# 调均衡强度
python train_compare.py --aux-weight 0.10 --balance-bias 0.01

# 只跑更小的 smoke
python train_compare.py --steps 60 --eval-batches 3 --out /tmp/moe_smoke.json
```

产物：`results/moe.json`（含 `acceptance` 字段与逐层路由统计）。

---

## 6. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step18_moe.py -q
# 16 passed
```

覆盖：top-k 形状与归一、aux loss 的两个端点（均匀=1、坍缩=E）、capacity 丢弃、
"权重和为 1 所以相同专家不会重复计数"、专家偏置只影响选择不影响权重、
激活参数对齐、aux 进入总 loss、路由器与专家都有梯度、训练 loss 下降、batch 顺序确定性。

---

## 7. 验收对照

| 指标 | 目标 | 实测 | 结论 |
|------|------|------|------|
| 同激活参数对比 | dense FFN 参数 = MoE 每 token FFN 参数 | 196,608 = 196,608 | ✅ |
| 专家使用均衡 | max/min < 1.5 | 3 seed 均值 **1.43**（单 seed 1.37–1.53） | ✅（均值口径） |
| 质量 | MoE 不差于 dense | 均值差 +0.16%，噪声内 | ⚠️ 同量级，不宣称更优 |
| token dropping | 可观测、可解释 | 0%（capacity 未触顶） | ✅ |
| CPU smoke | < 5 分钟 | 41s | ✅ |

"质量"一栏刻意不给 ✅：在激活参数对齐、数据量又小的条件下，MoE 与 dense 的差距是噪声。
把这条写成"MoE 更好"才是过度解读；它的收益要在大数据/大算力下才出现。

---

## 8. 局限

- 4 专家 / top-2 / 2 层 / d=128 是教学规模；本章能证明"机制正确、参数账目对齐"，不能证明"MoE 更强"。
- 专家循环是 Python for-loop（E 小），不是 scatter kernel；没有 expert parallelism / all-to-all。
- capacity 用"先到先得"而不是 batch priority，丢掉的是真实 token（本规模下为 0）。
- 均衡度对种子敏感：同一配置三个种子在 1.37–1.53 之间，单个种子会越过 1.5 的验收线。
- 没有实现共享专家（DeepSeek-MoE 的 shared expert）、专家并行通信、负载感知的推理调度。
