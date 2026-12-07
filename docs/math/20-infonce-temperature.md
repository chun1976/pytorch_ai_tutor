# InfoNCE：温度控制"难负样本"的权重

- 代码锚点: `step20/train_clip.py`, `step20/model.py`
- 图: `../figures/26-infonce-temperature.png`

## 原理

对比学习把"匹配对"当成 `B` 类分类问题。对一个正样本 `s⁺` 和若干负样本 `sᵢ`：

```
L = −log  exp(s⁺/τ) / Σ_i exp(sᵢ/τ)
```

CLIP 用**对称**形式：图像→文本与文本→图像各算一次，取平均。

## 推导（要点）

- 对正相似度的梯度：`∂L/∂s⁺ = −(1 − p⁺)/τ`，`p⁺` 是正样本的 softmax 概率；
  `τ` 越小，梯度越大——这就是"温度决定学习信号强度"。
- 极限行为：`τ→0` 变成只关注最难的负样本（易受噪声标签影响）；`τ` 大则近似均匀加权（学不到细粒度）。
- 有效负样本数受 batch 限制：batch 越大，负样本越多，`τ` 的最优值通常越小。

## 几何

左图：正相似度固定 0.8，横轴是最难负样本的相似度；`τ` 小时损失对"接近正的负样本"极其敏感。
右图：`|∂L/∂s⁺|` 随 `τ` 单调下降——温度是一个**梯度放大器**，不只是"平滑参数"。

## 应用

- `train_clip.py`：对称 InfoNCE + 检索指标（Step 20：digit acc 0.960，caption R@1 0.321）。
- `model.py`：可学习的 `logit_scale`（即 `1/τ`），是 CLIP 的常见做法。
- 温度与 batch 一起调：小 batch 下把 `τ` 压得太低，会退化成"只学最像的那一个"。

## 参考

- Learning Transferable Visual Models From Natural Language Supervision (CLIP): <https://arxiv.org/abs/2103.00020>
- Representation Learning with Contrastive Predictive Coding (InfoNCE): <https://arxiv.org/abs/1807.03748>
- Stanford CS231n（对比学习与度量学习）: <https://cs231n.stanford.edu/>
