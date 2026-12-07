# Step 19：长上下文（RoPE 扩展）

> **状态**：✅ v1 已实现（PI / NTK / YaRN + 两种 needle 任务）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 19
> **依赖**：Step 12 的 RoPE 实现与 `checkpoints/best.pt`（512 窗口）
> **运行设备**：CPU 可完整跑通（微调约 20 分钟，评测约 5–8 分钟/长度）
> **教程**：[step-19-long-context.md](step-19-long-context.md)

---

## 1. 解决什么问题

模型只在 512 token 上训练过，到 2k 推理时位置相位就进入未见区间。本章从零实现三种
training-free 的 RoPE 扩展，并在冻结权重的前提下测量"位置是否还能被访问"。

关键约束：**只换 RoPE 表**。权重、分词、任务、评测样本完全相同，否则测的就不是位置机制。

---

## 2. 目录

```
step19/
├── rope_ext.py        # raw / PI / NTK / YaRN 频率表 + 重建 buffer
├── needle.py          # 内容匹配 needle + 位置分桶 needle
├── train_needle.py    # 在训练窗口内学会任务（课程：64→128→256→512）
├── compare_rope.py    # 冻结权重，四种 RoPE 在 512 / 2048 / 4096 对比
├── results/           # rope*.json
└── step-19-long-context.md
```

`step12/model.py` 未被修改。

---

## 3. 协议

### 3.1 四种 RoPE

| 方法 | 频率变换 | 直觉 |
|------|----------|------|
| raw | `θ_i` 不变，位置直接外推 | 基线 |
| PI | `θ_i / s` | 把 2k 位置压回训练相位 |
| NTK | `base' = base·s^(d/(d-2))` | 高频几乎不动、低频大幅拉伸 |
| YaRN（简化） | 按波长分段缩放 + 注意力温度 | 高低频各管一段 |

### 3.2 任务

- **内容 needle**：序列埋 `KEY value`，末尾 `QUERY`，复述 value。考"能否找到内容"。
- **位置分桶 needle**：8 个 query id 分别指向 8 个**绝对区段**，考"能否按位置定位"。
  区段随长度按比例定义（512 时每桶 64 token，2048 时每桶 256 token）。

### 3.3 训练与评测

- 基座：`step12/checkpoints/best.pt`（512 窗口，30 步预训练）；
- 课程微调：64 → 128 → 256 → 512，每阶段验证；
- 冻结权重后只替换 RoPE 表，在 512（sanitty）与 2048 / 4096 上评测；
- 指标：exact-match 准确率；桶任务额外给每桶曲线。

---

## 4. 结果

### 4.1 任务可学性（先在窗口内做到高分）

| 任务 | 64 | 128 | 256 | 512 |
|------|----|-----|-----|-----|
| 内容 needle | 0.92 | 0.85 | 0.70 | **0.95**（课程微调后） |
| 位置分桶 | 0.95 | 0.81 | 0.86 | **0.92** |

不是一步到位：直接在 512 上练 600 步只到随机水平（0.076），必须渐进长度。

### 4.2 扩展对比（冻结权重）

内容 needle（2k: n=35/深度；4k: n=10/深度）：

| 长度 | raw | PI | NTK | YaRN | 最佳增益 |
|------|-----|----|-----|------|----------|
| 2048 | 0.840 | 0.903 (+6.3) | **0.920 (+8.0)** | 0.920 (+8.0) | +8.0pp |
| 4096 | 0.500 | **0.860 (+36.0)** | 0.780 (+28.0) | 0.760 (+26.0) | +36.0pp |

位置分桶（2k: n=20/桶；4k: n=10/桶）：

| 长度 | raw | PI | NTK | YaRN | 最佳增益 |
|------|-----|----|-----|------|----------|
| 2048 | 0.800 | 0.825 (+2.5) | **0.894 (+9.4)** | 0.831 (+3.1) | +9.4pp |
| 4096 | 0.375 | 0.650 (+27.5) | **0.713 (+33.8)** | 0.637 (+26.2) | +33.8pp |

### 4.3 三条可以直接用的结论

1. **2k（4×）不是硬外推**：512 窗口的模型在 2k 仍能检索（raw 0.80–0.84），最大可能增益只有 16–20pp；
   15pp 的验收线在 4× 处测不出来，到 8×（4k）才明确达标。
2. **PI 会牺牲短上下文**：2k 时 512 回退 −5pp；4k（factor 8）回退 **−25pp**。
   NTK 是唯一"短上下文几乎不退化、长上下文稳定"的方法（−0.6 ~ −2.5pp）。
3. **难度来源变了**：内容匹配靠 id，位置分桶靠绝对区段；后者让 2k 的 raw 从 0.84 降到 0.80，
   但没有改变"4× 还不够狠"这个事实。

---

## 5. 运行方式

```bash
cd step19 && source ../.env/bin/activate
export CUDA_VISIBLE_DEVICES=""

# 1) 课程微调（内容任务，约 11 分钟）
python train_needle.py --steps 400 --seq-len 64  --batch-size 16 --lr 1e-3 --n-values 16 --out checkpoints/needle.pt
python train_needle.py --steps 200 --seq-len 128 --batch-size 16 --lr 5e-4 --init checkpoints/needle.pt --out checkpoints/needle_cur128.pt
python train_needle.py --steps 200 --seq-len 256 --batch-size 8  --lr 5e-4 --init checkpoints/needle_cur128.pt --out checkpoints/needle_cur256.pt
python train_needle.py --steps 300 --seq-len 512 --batch-size 8  --lr 3e-4 --init checkpoints/needle_cur256.pt --out checkpoints/needle_cur512.pt

# 2) 冻结权重对比
python compare_rope.py --checkpoint checkpoints/needle_cur512.pt --target-len 2048 --n-per-depth 35
python compare_rope.py --checkpoint checkpoints/needle_cur512.pt --target-len 4096 --n-per-depth 10

# 3) 位置分桶任务（修复方案；同样是 64→128→256→512 课程）
python train_needle.py --task bucket --n-buckets 8 --steps 300 --seq-len 64  --batch-size 16 --lr 1e-3 --out checkpoints/bucket_cur64.pt
python train_needle.py --task bucket --n-buckets 8 --steps 200 --seq-len 128 --batch-size 16 --lr 5e-4 --init checkpoints/bucket_cur64.pt  --out checkpoints/bucket_cur128.pt
python train_needle.py --task bucket --n-buckets 8 --steps 200 --seq-len 256 --batch-size 8  --lr 5e-4 --init checkpoints/bucket_cur128.pt --out checkpoints/bucket_cur256.pt
python train_needle.py --task bucket --n-buckets 8 --steps 300 --seq-len 512 --batch-size 8  --lr 3e-4 --init checkpoints/bucket_cur256.pt --out checkpoints/bucket_cur512.pt
python compare_rope.py --task bucket --n-buckets 8 --checkpoint checkpoints/bucket_cur512.pt --n-per-depth 20
```

---

## 6. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step19_rope.py -q
# 16 passed
```

覆盖：raw 表与 Step 12 buffer 逐元素一致、PI 等于"缩小位置"、NTK 底数公式、YaRN 分段边界、
非法 factor、patch 后仍能前向、needle 的 KEY/value/QUERY 位置与标签、桶任务的 query id 与区段、
表长不足时抛明确错误。

---

## 7. 验收对照

| 指标 | 目标 | 实测 | 结论 |
|------|------|------|------|
| 机制实现 | PI / NTK / YaRN 从零 | 三种 + 基线，测试覆盖公式 | ✅ |
| 隔离 | 只换 RoPE 表 | 权重冻结、样本相同 | ✅ |
| 2k（4×）检索增益 | ≥15pp | 内容 +8.0pp / 分桶 +9.4pp | ⚠️ 未达标 |
| 4k（8×）检索增益 | — | 内容 **+36pp** / 分桶 **+33.8pp** | ✅ |
| 短上下文回退 | ≤2pp | NTK −0.6 ~ −2.5pp；PI 最多 −25pp | ⚠️ 仅 NTK 满足 |

**对 15pp 未达标的解释**：该阈值假设 2k 是"外推失效区"，但 512 窗口的 tiny 模型在 2k 仍能检索
（raw 0.80+），可用提升空间只有 16–20pp。数据支持"阈值应随基础窗口与任务难度重新标定"，
而不是简单判定实现失败。

---

## 8. 局限

- 模型极小（256d/4 层）且基座只训 30 步，"检索能力"是本章注入的，不是预训练涌现的；
- YaRN 是简化版（无 ramp、无按维分段），与论文实现有差距；
- 4k 评测每档只有 10 条，CI 约 ±10pp；
- 测试的是 training-free 外推；PI/YaRN 论文会配少量长上下文微调，本结果不代表其上限；
- 没有实现动态 NTK、YaRN 的 KV 重排，也没有测生成质量。
