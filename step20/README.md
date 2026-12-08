# Step 20：多模态（tiny CLIP + 投影层 + 图像描述）

> **状态**：✅ v1 已实现（MNIST + 模板 caption，10 类）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 20
> **依赖**：Step 12 的 char-level 分词器（复用词表）；MNIST（`step01/data`）
> **运行设备**：CPU 可完整跑通（CLIP 训练约 2 分钟，caption 训练约 2 分钟）
> **教程**：[step-20-multimodal.md](step-20-multimodal.md)

---

## 1. 这一步做什么

多模态的最小闭环是**共享嵌入空间**：图像和文本各自编码成一个向量，相关的对靠近、无关的对远离；
然后在这个空间上再接一个"由图像生成文本"的解码器。

本章用 MNIST + 模板 caption 把这个闭环完整实现：

- 图像编码器：3 层卷积 + 全局池化 → 128 维
- 文本编码器：2 层 Transformer（masked mean pool）→ 128 维
- 对称 InfoNCE + 可学习温度
- 冻结图像编码器后训练 caption 解码器（BOS/EOS、teacher forcing、贪心生成）

**范围声明**：10 个数字类、3 个句式模板，测的是"对齐/解码的管线是否成立"，
不是开放域 caption 能力。任何关于"多模态理解"的结论都只在这个范围内成立。

---

## 2. 目录

```
step20/
├── data.py           # MNIST 读取、模板 caption、BOS/EOS/PAD、检索 gallery
├── model.py          # ImageEncoder / TextEncoder / TinyCLIP / CaptionDecoder
├── train_clip.py     # 对比学习 + 检索评估（digit acc、caption R@1）
├── train_caption.py  # 冻结视觉编码器，训练图像条件解码器
├── results/multimodal.json
└── step-20-multimodal.md
```

---

## 3. 协议

| 项 | 取值 |
|----|------|
| 数据 | MNIST：训练 20,000 / 验证 2,000 |
| Caption | 3 个模板：`a photo of the digit {d}` / `the number {d}` / `an image showing {d}` |
| CLIP 训练 | 600 步，batch 128，AdamW 1e-3 + cosine，温度可学习 |
| 检索 gallery | 30 条（10 数字 × 3 模板） |
| Caption 训练 | 600 步，batch 128，视觉编码器**冻结**，单模板（`a photo of the digit {d}`） |
| 生成 | 贪心解码，遇到 `<eos>` 停止 |

为什么 caption 只用单一模板：给定一张图，三个模板都"正确"，解码器无法从图像判断该用哪一句；
多模板会让 exact-match 变成掷骰子。CLIP 仍用三模板（文本侧更丰富，检索更有区分度）。

---

## 4. 实测结果（CPU，单线程）

### 4.1 CLIP 检索

| 指标 | 实测 | 随机基线 | 结论 |
|------|------|----------|------|
| digit accuracy（图 → 30 条 gallery，取 top-1 的数字） | **0.960** | 0.100 | 显著高于随机 |
| caption R@1（图 → 该图对应的具体模板实例） | **0.321** | 0.033 | 高于随机，但受模板歧义限制 |

同一数字的 3 个模板在语义上等价，模型无法从图像判断训练时用的是哪一句，
所以 caption R@1 的理论上限约为 1/3；**digit accuracy 才是这个任务的真实检索指标**。

对比损失：`4.909 → 2.755`（batch=128，随机基线 ln128≈4.85）。

### 4.2 图像描述

| 指标 | 实测 |
|------|------|
| caption loss（teacher forcing） | **2.042 → 0.005** |
| exact-match（200 张验证图） | **0.950** |
| token accuracy | **0.998** |

失败样例集中在被 CLIP 误分类的数字上（例如把 7 描述成 0），不是解码器不会写句子。

---

## 5. 运行方式

```bash
cd step20 && source ../.env/bin/activate
export CUDA_VISIBLE_DEVICES=""

python train_clip.py        # 600 步，约 103s
python train_caption.py     # 600 步，约 110s
```

产物：`checkpoints/clip.pt`、`checkpoints/caption.pt`（gitignored）、`results/multimodal.json`。

---

## 6. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step20_multimodal.py -q
# 11 passed
```

覆盖：BOS/EOS/PAD 布局、固定模板、30 条 gallery、`decode_ids` 在 EOS/PAD 处截断、
图像嵌入 L2 归一、文本编码器忽略 padding、对比损失形状与梯度、均匀 logits 时的损失 = ln B、
解码器因果性、padding 不参与 loss、EOS 提前停止。

---

## 7. 验收对照

| 指标 | 目标 | 实测 | 结论 |
|------|------|------|------|
| 检索 R@1 显著高于随机 | > 随机基线 | digit 0.960 vs 0.100；caption 0.321 vs 0.033 | ✅ |
| caption loss 下降 | 明显下降 | 2.042 → 0.005 | ✅ |
| 端到端可复现 | 两个脚本即可 | 103s + 110s | ✅ |

---

## 8. 局限（重要）

- **只有模板 caption**：模型学的是"这张图是数字 d"，不是开放域描述；不能外推到自然图像。
- **只有 10 类**：检索与描述的难度被大幅压缩，CLIP 论文里的零样本迁移在这里不成立。
- **batch 内负样本**：真实 CLIP 用上万级 batch；本实现 128，负样本多样性有限。
- **没有图像增广 / 没有难负样本挖掘**，也没有多模板一致性训练（可用"三模板同图"做正样本）。
- 文本编码器复用 Step 12 的 char-level 词表，不是多模态语料训练的子词表。

---

## GPU 实测（Kaggle T4，2026-12-08）

在 `experiments/backfill` 套件里重跑（从头训练，非 CPU 结果）：

| 任务 | 配置 | 结果 |
|---|---|---|
| CLIP | 300 步，batch 128，seq 32 | digit acc **0.879**；caption R@1 **0.299**；loss 4.884 → 3.016；30.5 s |
| caption（冻结视觉） | 200 步 | exact-match **0.83**；token acc **0.993**；loss 1.997 → 0.021；58.8 s |

两次都踩到同一类 bug：训练循环与 `evaluate()` 里的张量没有搬到模型所在设备
（`images/tokens/labels/torch.arange`），修复后才有上述数字。CPU 与 GPU 的步数/初始化不同，
**不要把这两行与 CPU 基准直接对比**。
