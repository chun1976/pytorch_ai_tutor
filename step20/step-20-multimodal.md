# Step 20 教程：tiny CLIP 与图像描述

> 配套代码：`step20/`　｜　结果：`step20/results/multimodal.json`
> 前置：Step 12（char 分词器 / Transformer block）、Step 16（"指标要能对得上口径"）

多模态的核心不是"更大的模型"，而是**两个模态如何进入同一个空间**。本章用 MNIST 把这个
空间建起来，并在它上面接一个解码器，完整走一遍"对齐 → 检索 → 生成"。

---

## 1. 目标与边界

**做**：图像/文本双编码器、对称 InfoNCE、可学习温度、30 条 gallery 的检索、冻结视觉编码器的
图像条件描述。

**不做**：开放域 caption、零样本分类、自然图像、跨模态生成。MNIST 只有 10 类、模板只有 3 句，
任何结论都只在这个范围内成立。

---

## 2. 对比学习：为什么是 InfoNCE

一个 batch 有 B 对 (图, 文)。把图像的 B 个向量与文本的 B 个向量做点积，得到 `B×B` 的相似度矩阵：
对角线是正样本，其余 `B²−B` 个是负样本。对称损失：

```
L = ½ [ CE(logits, arange(B)) + CE(logitsᵀ, arange(B)) ]
logits = τ · Î T̂ᵀ,   Î = I/‖I‖,  T̂ = T/‖T‖
```

三个细节：

1. **L2 归一化**：让点积只反映方向，不反映模长；否则模型会靠"把模长拉大"来降低损失。
2. **可学习温度 τ**：`logit_scale = ln(1/0.07)` 初始化，训练中自动调节"软硬"。
   τ 太小 → 只学最难的负样本、训练不稳；太大 → 负样本几乎不起作用。
3. **对称**：只做 image→text 会让图像侧偷懒；对称损失强迫两个方向都可检索。

batch=128 时随机基线是 `ln 128 ≈ 4.85`；实测损失从 4.91 降到 2.76，说明对齐确实发生了。

---

## 3. 两个编码器与"投影层"

| 模块 | 结构 | 输出 |
|------|------|------|
| ImageEncoder | Conv(1→32)→pool→Conv(32→64)→pool→Conv(64→128)→GAP→Linear | 128-d，L2 归一 |
| TextEncoder | Embedding+BOS/EOS → 2×Transformer(128, 4 heads) → masked mean pool → Linear | 128-d，L2 归一 |

"投影层"在这里就是两个 `Linear(128,128)`。它的作用不是升维，而是**把各模态自己的表示
搬到同一个度量空间**：卷积特征与 Transformer 特征的尺度、方向都不同，直接点积没有意义。

文本侧的 masked mean pool 只对非 `<pad>` 位置求平均（测试里验证了"补多少 pad 都不改变输出"）。

---

## 4. 数据：模板 caption 的坑

3 个模板：

```
a photo of the digit {d}
the number {d}
an image showing {d}
```

**CLIP 用三个模板**（文本侧更丰富，检索有区分度），**caption 解码器只用第一个**。
原因：给定一张图，三句话都对，解码器无法从图像判断训练时用的是哪一句；
多模板训练会让 exact-match 变成"猜模板"，即使模型完全学会了内容也拿不到高分。

同理，检索指标要分开看：

- `digit accuracy`：top-1 命中的 caption 属于同一数字 → 语义正确，实测 0.960；
- `caption R@1`：top-1 恰好是训练时的那一句 → 受模板歧义限制，理论上限约 1/3，实测 0.321。

**只看 caption R@1 会低估模型**，只看 digit accuracy 又会高估模板多样性——两个都要报。

---

## 5. 图像描述：冻结视觉，只学解码

```
image → ImageEncoder（冻结）→ 128-d → Linear → 1 个 prefix token
[BOS] + caption + [EOS] → token embedding + 位置编码
prefix + tokens[:-1] → 因果 Transformer → 逐位置 logits → 预测 tokens[1:]
```

要点：

- **冻结视觉编码器**：本章要验证的是"对齐后的图像嵌入是否足以条件化语言生成"。
  如果同时训练视觉，掉点时分不清是"图像特征差"还是"解码器差"。
- **BOS / EOS**：BOS 提供"开始写"的信号，EOS 让模型学会停；没有 EOS 时生成会一直续写垃圾
  （我们在实现中就踩过这个坑：token 准确率 0.97 但 exact-match 0）。
- **因果 mask**：第 t 个位置只能看见 ≤t 的输入；测试里验证"改最后一个输入 token 不影响前面的 logits"。
- **贪心解码**：模板任务不需要采样；遇到 EOS 即停。

实测：loss 2.042 → 0.005，exact-match 0.950，token accuracy 0.998。

---

## 6. 结果怎么读

| 指标 | 数值 | 说明 |
|------|------|------|
| CLIP digit acc | 0.960 | 10 类，随机 0.10；说明图像-数字语义对齐成功 |
| CLIP caption R@1 | 0.321 | 30 条 gallery，随机 0.033；模板歧义下的上限约 1/3 |
| caption exact-match | 0.950 | 200 张验证图，单模板 |
| caption token acc | 0.998 | 错误的 5% 几乎都源于数字分类错，而不是句子不会写 |

失败分析：把 7 描述成 0 的样例，回溯到 CLIP 的 digit 预测就是 0。**生成错误继承了检索错误**，
这正说明"冻结视觉 + 只学解码"的设计让误差来源可定位。

---

## 7. 与真实 CLIP 的差距（不要外推）

| 维度 | 本章 | CLIP（论文） |
|------|------|--------------|
| 数据 | 60k MNIST | 4 亿图文对 |
| 类别 | 10 | 开放域 |
| batch | 128 | 32k |
| 文本 | 3 个模板 | 自然语言 |
| 目标 | 管线可跑通 | 零样本迁移 |

所以本章能回答的是"对比学习 + 投影 + 条件解码能不能在最小规模上跑通、指标是否按预期变化"，
不能回答"多模态模型是否理解世界"。

---

## 8. 复现

```bash
cd step20
export CUDA_VISIBLE_DEVICES=""
python train_clip.py       # → digit_acc / caption_r1
python train_caption.py    # → loss / exact_match / 样例
```

---

## 9. 思考题

1. **温度的作用**：把 `logit_scale` 固定为 1 与保持可学习，检索指标会怎么变？为什么 CLIP 论文要
   对 τ 做裁剪（clamp）？
2. **模板歧义**：如果改成"三个模板都作为正样本"（同一图像与三条文本都算正），loss 该怎么写？
   这样能提高 caption R@1 吗？
3. **难负样本**：在 10 类任务里，负样本几乎都是不同数字，难度太低。设计一个"同数字不同模板"
   作为难负样本的训练方案，并预测 digit accuracy 与 caption R@1 的变化。
4. **冻结 vs 联合训练**：如果 caption 训练时解冻视觉编码器，exact-match 会升还是降？
   过拟合风险在哪里？
5. **评价口径**：为什么 `caption R@1` 的上限是 1/3 而不是 1？如果 gallery 改成 10 条（每数字一句），
   两个指标分别会变成什么？
