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

### 4.1 诊断：为什么没有收益（`diagnose_moe.py`）

只看 val_loss 只能得到"没赢"，`results/diagnose.json` 直接测因果链上的中间变量：

| 诊断项 | 实测 | 含义 |
|--------|------|------|
| 唯一字符 / 重复轮数 | 24,846 字符，train 重复 5 轮 | 语料是重复样本，不是 394k 新信息 |
| 唯一 token / 参数 | dense 0.057，MoE 0.039 | 距 20:1 差 **352×** |
| train−val gap（400 步） | dense 1.36 nats，MoE 1.29 nats，均**扩大** | 两个模型都在记忆训练集 |
| 路由熵 / ln E | 0.674、0.693 | 路由明显偏离均匀 → 专家被区分使用 |
| 专家两两输出余弦 | 0.177、0.103（均值 0.14） | **专家确实分化，不是复制品** |

结论（脚本的 `verdict`）：容量真实存在、专家也真的分工了，但唯一数据比 20:1 的经验值少 352 倍，
多出来的容量被"记忆"吃掉，无法转成验证集收益。gap 持续扩大是这个判断的直接证据。

这也修正了一个常见假设："MoE 没效果一定是因为路由坍缩/专家雷同"。本实验里两者都没发生，
瓶颈在数据。要看到正结果，唯一字符至少要 5M（≈11 tokens/param），理想 8.8M（20:1）——
本地 24.8k 字符的重复语料不可能达到。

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

# 诊断：数据充足度 / gap 曲线 / 路由熵 / 专家冗余（约 42s）
python diagnose_moe.py --steps 400
```

产物：`results/moe.json`（含 `acceptance`、`seed_runs` 与逐层路由统计）、
`results/diagnose.json`（四项诊断 + `verdict`）。

---

## 6. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step18_moe.py -q
# 22 passed
```

覆盖：top-k 形状与归一、aux loss 的两个端点（均匀=1、坍缩=E）、capacity 丢弃、
"权重和为 1 所以相同专家不会重复计数"、专家偏置只影响选择不影响权重、
激活参数对齐、aux 进入总 loss、路由器与专家都有梯度、训练 loss 下降、batch 顺序确定性；
以及诊断侧：均匀路由的熵 = ln E、相同专家余弦 = 1、gap 三种趋势、充足度算术、verdict 的四个分支。

---

## 7. 验收对照

验收分两层：**机制必须正确**（可判定、与数据 regime 无关），**质量结论只报告不设门槛**。

| 指标 | 目标 | 实测 | 结论 |
|------|------|------|------|
| 机制：激活参数对齐 | dense FFN = MoE 每 token FFN | 196,608 = 196,608（差额仅路由 1,024） | ✅ |
| 机制：路由与专家可训练 | 梯度非零、路由不坍缩 | 熵比 0.67–0.69；专家余弦 0.10–0.18 | ✅ |
| 均衡 | 3 seed 均值 max/min < 1.5 | **1.43**（单 seed 1.37–1.53） | ✅（均值口径） |
| 容量核算 | drop 可解释 | 0%，capacity 未触顶 | ✅ |
| 质量结论 | 报告差异 + 置信区间，不作优劣断言 | +0.0053 nats，95% CI ±0.112 → **未检出差异** | ✅（口径已改） |
| "MoE 更优" | 需 ≥5M 唯一字符再验 | 本地语料 24.8k，未验证 | ➖ 待真实语料 |
| CPU smoke | < 5 分钟 | 41s（诊断 42s） | ✅ |

把"MoE 更好"写成验收门槛是错的：它随数据 regime 变化，会把"实验没做出想要的结果"判成"实现有 bug"。
3 个种子也分辨不出 0.02 nats 的差异（需要约 20 个种子），所以只能写"未检出差异"，不能写"两者相等"。

---

## 8. 局限

- 4 专家 / top-2 / 2 层 / d=128 是教学规模；本章能证明"机制正确、参数账目对齐"，不能证明"MoE 更强"。
- 专家确实分化了（余弦 0.10–0.18），但分化发生在训练集上（gap 扩大），不等于可泛化的分工。
- 专家循环是 Python for-loop（E 小），不是 scatter kernel；没有 expert parallelism / all-to-all。
- capacity 用"先到先得"而不是 batch priority，丢掉的是真实 token（本规模下为 0）。
- 均衡度对种子敏感：同一配置三个种子在 1.37–1.53 之间，单个种子会越过 1.5 的验收线。
- 没有实现共享专家（DeepSeek-MoE 的 shared expert）、专家并行通信、负载感知的推理调度。
