# Step 18：Mixture of Experts（MoE）

> **状态**：✅ v1 已实现（top-k 路由 / capacity / 负载均衡 / dense 对照）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 18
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
| MoE（4 专家 / top-2） | 635,776 | 439,168 | 3.3589 | 3.2979 | 3.2879 | 3.3149 |

- **质量**：Δ = **−0.058**（−1.7%），三个种子方向一致；但 3 个种子的 95% CI 是
  [−0.167, +0.052]，仍跨 0 → 只能说"点估计一致偏向 MoE，3 seed 分辨不出来"。
  真正把它分辨出来的是 §4.2 的配对曲线实验（16 个检查点）。
- **口径**：表中是 **CE**。早期版本把 `aux_weight·aux` 也算进验证损失，凭空给 MoE 加了 ~0.06 nats，
  直接导致"MoE 无收益"的错误结论。`train_compare.metric_loss()` 现在强制只报 CE。
- **均衡**：max/min = 1.40 / 1.53 / 1.37，均值 1.43、中位数 1.40（目标 < 1.5）。
  单个种子会越过 1.5，所以验收按 3 seed 均值，并在结果文件里保留每个种子的分布。
- **token dropping**：三个种子均为 0%（capacity = 1.25 未触顶）。
- aux loss ≈ 2.06（均匀路由的理论下界是 1.0）。

均衡与 aux 权重的权衡（seed 0，CE 口径，dense = 3.4671）：

| aux 权重 | 专家偏置步长 | max/min | MoE CE |
|----------|--------------|---------|--------|
| 0.01 | 0.01 | 1.60 | 3.3609 |
| **0.03** | **0.02** | **1.40** | **3.3589** |
| 0.05 | 0.03 | 1.51 | 3.4223 |
| 0.10 | 0.01 | 1.33 | 3.3844 |

aux 越大路由越均衡，但质量没有单调变差：四个设置都在 3.36–3.42，差异与种子噪声同量级，
且全部优于 dense。旧版本这里写"aux 越大质量越差"，是因为把 `aux_weight·aux` 算进了损失
（aux=0.10 时凭空多 0.2）。**同一张表，换个口径结论就反了。** 0.03/0.02 是默认值。

### 4.1 诊断：为什么没有收益（`diagnose_moe.py`）

只看 val_loss 只能得到"没赢"，`results/diagnose.json` 直接测因果链上的中间变量：

| 诊断项 | 实测 | 含义 |
|--------|------|------|
| 唯一字符 / 重复轮数 | 24,846 字符，train 重复 5 轮 | 语料是重复样本，不是 394k 新信息 |
| 唯一 token / 参数 | dense 0.057，MoE 0.039 | 距 20:1 差 **352×** |
| train−val gap（400 步） | dense 1.36 nats，MoE 1.29 nats，均**扩大** | 两个模型都在记忆训练集 |
| 路由熵 / ln E | 0.674、0.693 | 路由明显偏离均匀 → 专家被区分使用 |
| 专家两两输出余弦 | 0.177、0.103（均值 0.14） | **专家确实分化，不是复制品** |

结论（脚本的 `verdict`）：专家确实分化了，但唯一数据比 20:1 少 352 倍，容量主要花在记忆训练集上；
在这个数据量下，3 seed 的端点检验分辨不出那点真实增益。

这也修正了一个常见假设："MoE 没效果一定是因为路由坍缩/专家雷同"。本实验里两者都没发生，
瓶颈在数据——§4.2 把数据补到 8.8M 字符后，同一套代码立刻测出 MoE 的小幅优势。

偏置步长本身不是万能旋钮：把 γ 从 0.02 提到 0.05，seed 0 从 1.40 变差到 1.60、seed 2 从 1.37
变好到 1.28。**均衡度的种子方差是本规模下的固有现象**，靠调 γ 消不掉，只能用多种子报告。

### 4.2 语料规模实验：把 tokens/param 从 0.057 提到 13–19

同一套模型/优化配置，只换语料（`build_corpus.py` 构建，train/val 不相交、验证集不重复），
训练 8000 步 ≈ 8.19M token ≈ 0.93 epoch，每 500 步评估一次，用 16 个检查点做**配对**比较：

| 语料 | 词表 | tokens/param | dense CE | MoE CE | Δ（MoE−dense） | 95% CI | 判定 |
|------|------|--------------|----------|--------|----------------|--------|------|
| wikitext-103 | 1076 | 18.9 | 1.5338 | 1.5151 | **−0.0142** | [−0.0234, −0.0050] | moe_better |
| 本地书籍（8.8M 字符） | 2442 | 13.5 | 1.3782 | 1.3423 | **−0.0346** | [−0.0376, −0.0316] | moe_better |

两个不同领域、不同词表的语料给出同方向、CI 不含 0 的结论：**数据足够时 MoE 的小幅优势是真实的**，
幅度 0.9%–2.5%（相对），远小于"MoE 更强"的流行叙事，但不再是噪声。
均衡 1.098 / 1.106，drop 0，瓶颈不在路由。

> 为什么配对曲线能分辨、3 seed 端点不能：前者是同一模型在 16 个训练阶段上的成对差值，
> 后者把每个种子压成一个数字，种子方差（σ≈0.044）直接盖住了 0.02 量级的效应。

### 4.3 交叉点：四个规模点（`docs/scaling-points.md`）

固定语料池/分词器/验证集，只改训练数据量（嵌套子集，每点 1 epoch）：

| 数据量 | tokens/param | dense CE | MoE CE | Δ（终值） | 判定 |
|--------|--------------|----------|--------|-----------|------|
| 1.1M | 2.54 | 1.8342 | 1.8436 | +0.0094 | 未分辨 |
| 2.2M | 5.08 | 1.6889 | 1.6969 | +0.0080 | MoE 略差 |
| 4.4M | 10.16 | 1.6065 | 1.5781 | **−0.0284** | MoE 更好 |
| 8.8M | 20.31 | 1.5333 | 1.5123 | **−0.0210** | MoE 更好 |

拟合 `L(D)=L∞+a·D^(−α)`：dense (α=0.56, L∞=1.401, R²=0.998)、MoE (α=0.51, L∞=1.332, R²=0.999)。
两曲线交点 **≈1.98M token（≈4.6 tokens/param）**，但 4 点只有 1 个自由度，可信表述是
"交叉点在 2–4.5M token（5–10 t/p）之间"。

两个反直觉的细节：
- 不是单调的：MoE 在 5 t/p 略差（容量成本先到），到 10 t/p 才转正；
- 交叉点几乎正好落在最初想做的 "2M 方案" 上——那正是最难分辨的位置，也解释了为什么 2M 版本注定模糊。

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

# 语料规模实验（需要先构建语料，见 memo）
python build_corpus.py --source hf --chars 8800000 --out-dir data/hf10m
python build_corpus.py --source local --root <books-dir> --chars 8800000 --out-dir data/books8m
# 三方切分（可选；默认 --dev-chars=0/--test-chars=0 保持旧 98/2 行为）：
python build_corpus.py --source hf --hf-config wikitext-103-raw-v1 \
  --chars 8800000 --dev-chars 400000 --test-chars 400000 --out-dir data/tri
python run_corpus_experiment.py --data-dir data/hf10m --steps 8000 --out results/corpus_hf.json
python run_corpus_experiment.py --data-dir data/books8m --steps 8000 --out results/corpus_books.json

# 交叉点 sweep（4 点，每点 1 epoch，合计约 60 分钟）
python build_scaling_points.py --pool data/hf10m --chars 1100000 2200000 4400000 8800000
python run_corpus_experiment.py --data-dir data/scaling/1.1M --steps 1075  --eval-every 250 --out results/scaling_1.1M.json
python run_corpus_experiment.py --data-dir data/scaling/2.2M --steps 2149  --eval-every 250 --out results/scaling_2.2M.json
python run_corpus_experiment.py --data-dir data/scaling/4.4M --steps 4297  --eval-every 250 --out results/scaling_4.4M.json
python run_corpus_experiment.py --data-dir data/scaling/8.8M --steps 8594  --eval-every 250 --out results/scaling_8.8M.json
python fit_scaling_moe.py --runs results/scaling_*.json --out results/scaling_fit.json
```

产物：`results/moe.json`（含 `acceptance`、`seed_runs` 与逐层路由统计）、
`results/diagnose.json`（四项诊断 + `verdict`）。

---

## 6. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step18_moe.py -q
# 38 passed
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
| 质量（小语料） | 报告差异 + CI，不作断言 | Δ=−0.058，3 seed CI 跨 0 → 未分辨 | ✅ |
| 质量（够数据） | 配对曲线 CI 不含 0 | 两个语料 Δ=−0.014 / −0.035；缩放 sweep 4.4M/8.8M 同向 | ✅ |
| 交叉点 | 4 个规模点拟合 | ≈1.98M token（4.6 t/p）；实证区间 2–4.5M | ✅（点估计） |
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
- 语料实验每个语料只有 1 个种子（配对曲线降低了方差，但不能替代多种子稳定性检验）。
- 两个语料都是英文/中英混合技术文本，结论不代表通用语料的最优交叉点。
- 没有实现共享专家（DeepSeek-MoE 的 shared expert）、专家并行通信、负载感知的推理调度。
