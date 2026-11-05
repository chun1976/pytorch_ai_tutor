# Step 15：模型量化入门

> **运行设备**：量化校准可在 CPU；QAT / QLoRA 微调建议云端 GPU（**≥8GB 显存**）。本文数字为 CPU 基线。

> 本步讲解大模型推理加速的核心技术——**量化（Quantization）**。我们将从最基础的 per-channel int8 对称量化出发，逐步介绍 PTQ、QAT、GPTQ-lite 和 NF4/QLoRA，并通过真实代码演示每一步的精度、存储和速度差异。

---

## 学习目标

1. 理解**对称/非对称量化**、**per-tensor vs per-channel** 的区别
2. 掌握 **PTQ（后训练量化）** 的基本流程和误差来源
3. 了解 **QAT（量化感知训练）** 的工作原理及 STE 梯度技巧
4. 学习 **GPTQ 的核心思想**（二阶 Hessian 补偿）及本实现的简化
5. 理解 **NF4 / QLoRA** 的设计动机与实现细节
6. 能在自己的模型上运行并对比四种量化方法

---

## 核心概念速查

| 术语 | 含义 |
|------|------|
| **Symmetric quantization** | 量化范围对称于 0，scale = max(|W|) / 127 |
| **Asymmetric quantization** | 量化范围不对称，需要 zero-point 偏移 |
| **Per-tensor** | 整个权重矩阵共用一个 scale |
| **Per-channel** | 每个输出通道（row）独立一个 scale，效果更好 |
| **PTQ** | Post-Training Quantization：训练完成后直接量化 |
| **QAT** | Quantization-Aware Training：训练过程中模拟量化噪声 |
| **STE** | Straight-Through Estimator：前向量化，反向直通 |
| **GPTQ** | 使用 Hessian 信息做逐通道误差补偿的量化方法 |
| **NF4** | Normal Float 4-bit，4 个比特的自定义 codebook |
| **QLoRA** | QLoRA = NF4 量化基座 + LoRA 低秩适配微调 |

---

## 1. Per-channel Int8 对称量化

### 公式

对权重矩阵 $W \in \mathbb{R}^{out \times in}$，按输出通道（行）独立计算 scale：

$$s_j = \frac{\max_i |W_{ji}|}{127}$$

$$q_j = \text{round}\left(\frac{W_j}{s_j}\right), \quad q_j \in [-127, 127]$$

反量化：

$$\hat{W}_j = q_j \cdot s_j$$

### 代码实现

```python
def quantize_per_channel_int8(weight):
    abs_max = weight.abs().max(dim=-1, keepdim=True).values
    scales = (abs_max / 127.0).clamp(min=1e-8)   # 防止全零行除零
    qweight = (weight / scales).round().clamp(-127, 127).to(torch.int8)
    return qweight, scales
```

### 为什么 per-channel 优于 per-tensor？

- 不同通道的权重分布可能差异很大（某些神经元激活强，某些弱）
- per-channel 让每个通道有自己的精度预算
- 实验中 per-channel 通常能将 PPL 劣化控制在 0.1 以内

---

## 2. PTQ：后训练量化

### 流程

1. 加载预训练 fp32 模型
2. 直接对每个 `nn.Linear` 的权重做 per-channel absmax 量化（**本实现不做校准**，weight-only PTQ 不需要激活统计）
3. 替换为 `QuantLinear`（保存 int8 buffer + scales）
4. 评估量化后模型的 PPL / 存储 / 速度

### 关键设计选择

- **真实存储、模拟计算**：`QuantLinear` 会把权重固化为 int8 buffer（+ per-channel scale），因此**实际存储确实变为 1/4**；但前向时仍要反量化回 fp32 再做 matmul，所以不会自动变快。要获得推理加速需要 int8 kernel（如 bitsandbytes / GPTQ CUDA kernel）。
- **不替换 lm_head 和 embedding**：输出头和嵌入层的值域跨度大，量化后容易崩溃。
- **校准数据的作用**：理论上 per-channel weight-only 量化不需要激活统计，但更高级的量化（如 smoothquant）需要。**本实现仅做 weight-only PTQ**。

### 运行

```bash
cd step15
CUDA_VISIBLE_DEVICES="" ../.env/bin/python quantize_ptq.py \
    --checkpoint ../step11/checkpoints/latest.pt \
    --device cpu --eval-samples 20 --seq-len 128 \
    --out results/ptq.json
```

### 预期结果

| 指标 | fp32 | int8 PTQ（实测） |
|------|------|------------------|
| 存储 | 16.42 MB | 4.20 MB（**3.91x**） |
| PPL | 94.2545 | 94.2868（**+0.032**） |
| 速度 | ~10872 tok/s | ~7113 tok/s（反量化开销，未加速） |

---

## 3. QAT：量化感知训练

### 核心思想

PTQ 的误差来源于**训练分布与量化分布的偏移**。QAT 的思路是：在训练过程中**模拟量化噪声**，让模型学会适应量化误差。

### STE（Straight-Through Estimator）

前向传播时执行量化操作，反向传播时**忽略量化操作的梯度**，直接让梯度流过原始权重：

$$\frac{\partial \mathcal{L}}{\partial W} \approx \frac{\partial \mathcal{L}}{\partial \hat{W}}$$

```python
def _fake_quant(self, w):
    abs_max = w.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8)
    scale = abs_max / 127.0
    w_q = (w / scale).round().clamp(-127, 127)
    # STE：反向时绕过 round/clamp
    return w + (w_q.float() * scale - w).detach()
```

### 训练流程

1. 将模型中所有 `nn.Linear` 替换为 `FakeQuantLinear`
2. 仅优化 `FakeQuantLinear` 的权重（base 冻结）
3. 在指令数据上训练 20–50 步
4. 对比训练前后的 PPL

### 运行

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python quantize_qat.py \
    --steps 30 --batch-size 2 --lr 1e-4 --device cpu \
    --out results/qat.json
```

**实测（20 步，CPU）**：PPL `94.2868 → 74.5638`，平均 loss 4.91，fp32 等效存储 16.48 MB。
（这个模型本身欠训练，QAT 的微调收益里混有「继续训练」的成分，不能全部归因于量化感知。）

### QAT vs PTQ

| 方面 | PTQ | QAT |
|------|-----|-----|
| 是否需要重新训练 | 否 | 是（少量步骤） |
| 精度保持 | 较好 | 更好 |
| 训练成本 | 低 | 低（仅几步） |
| 适用场景 | 快速部署 | 精度敏感场景 |

---

## 4. GPTQ-lite：二阶误差补偿

### GPTQ 的核心思想

GPTQ（**G**enerative **P**re-trained **T**ransformer **Q**uantization）通过**逐通道二阶优化**来最小化量化后的输出误差：

$$\min_{Q} \| W - Q \|_{H}^2$$

其中 $H$ 是输入的 Hessian 矩阵（$H = X X^T / N$）。

### 本实现的简化

真实 GPTQ 需要：
1. **Cholesky 分解** Hessian（$O(n^3)$ 复杂度）
2. **Activation reorder（act-order）**：按通道重要性顺序逐个量化
3. 逐层递归更新后续层的权重

**本实现的简化版（GPTQ-lite）**：
- 使用**完整 Hessian 逆**（`H = XᵀX/N + λI`，`torch.linalg.inv`）
- 按输入通道逐列量化，并把量化残差补偿到后续列
- 不做 act-order（不重排通道）

### 公式（逐列误差补偿）

$$H = \frac{1}{N} X^T X + \lambda I,\qquad H^{-1} \approx \text{inv}(H)$$

对第 $i$ 列：

$$q_i = \text{quant}(W_{:,i}),\qquad
e_i = W_{:,i} - \text{dequant}(q_i)$$

$$W_{:,i+1:} \leftarrow W_{:,i+1:} - e_i \cdot \frac{H^{-1}_{i,i+1:}}{H^{-1}_{i,i}}$$

这比只做 per-channel absmax 的 PTQ 多了一步「把当前列的量化误差提前补偿到剩余列」。

### 运行

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python gptq_lite.py \
    --device cpu --calib-batches 4 --out results/gptq.json
```

### 与真实 GPTQ 的差异

| 特性 | 真实 GPTQ | GPTQ-lite（本实现） |
|------|-----------|---------------------|
| Hessian 形式 | 完整矩阵 + Cholesky | 完整矩阵逆（`inv`，数值更稳时可用 Cholesky） |
| Act-order | 是 | 否 |
| 逐层递归更新 | 是 | 否 |
| 精度 | 最优 | 略优于 PTQ |
| 速度 | 慢 | 快 |

---

## 5. NF4 / QLoRA：4 比特低秩适配

### NF4（Normal Float 4-bit）

NF4 是 QLoRA 论文提出的 4-bit 量化方案，其 codebook 不是均匀分布，而是基于**标准正态分布的分位数**设计，使量化误差在统计上更优：

```python
NF4_CODEBOOK = [
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
     0.0796,  0.1609,  0.2461,  0.3379,  0.4407,  0.5626,  0.7230,  1.0
]
```

量化步骤：
1. 将权重分块（每块 64 个元素）
2. 每块按 absmax 归一化到 [-1, 1]
3. 贪心映射到最近 codebook 值
4. 两个索引打包成一个 uint8（4 bit + 4 bit）

### QLoRA 架构

```
         NF4 量化基座（冻结）
              ↓
     ┌─────────────────┐
     │  NF4Linear      │
     │  base: NF4 @ x  │
     │  + scale*lora_B │
     │      (lora_A(x))│
     └─────────────────┘
```

- Base 权重以 NF4 格式存储（冻结，`register_buffer` 保存 packed + scales）
- LoRA A/B 为 fp32 可训练参数
- Forward 时 dequantize NF4 → 加 LoRA 修正
- **本实现只替换 attention 的 Q/K/V 投影**（不含 FFN），以保持可训练比例 < 1%
- 原 Linear 的 bias 会保留（早期版本曾丢失，已修复）

### 运行

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python qlora_nf4.py \
    --steps 30 --device cpu --out results/qlora.json
```

### 预期结果

| 指标 | 值 |
|------|-----|
| 可训练参数比例 | **0.69%**（< 1%） |
| 存储 | **2.35 MB → 6.98x 压缩**（vs fp32 16.42 MB） |
| PPL | 未微调 94.71（+0.45）；20 步 QLoRA 后 94.44 |
| CPU 训练时间 | 20 步 < 1 分钟 |

---

## 6. 完整基准测试

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python benchmark.py --device cpu
```

输出（实测）：

```
## 量化方法对比基准
| 方法      | PPL   | PPL Δ | 存储(MB) | 压缩比 | 速度(tok/s) |
|-----------|-------|-------|----------|--------|-------------|
| fp32 baseline | 94.2545 | — | 16.416 | 1.00x | 10872 |
| PTQ int8    | 94.2868 | +0.0323 | 4.198 | 3.91x | 7113 |
| GPTQ-lite   | 94.2587 | +0.0043 | 4.198 | 3.91x | 7086 |
| QLoRA NF4   | 94.7093 | +0.4548 | 2.350 | 6.98x | 4979 |

> 速度是单次 CPU 前向的 token/s，受机器负载影响较大；重点是**存储是真实下降的**，
> 而 PTQ/GPTQ 前向仍需反量化，所以不会比 fp32 更快。
```

---

## 失败模式与调试

### 1. PPL 异常飙升（> 10）
- 原因：per-tensor 量化或 outlier 权重未处理
- 解决：改用 per-channel；检查是否有极大权重要素

### 2. NF4 打包错位
- 原因：权重尺寸不是 block_size 的倍数
- 解决：确保 padding 逻辑正确（本实现已处理）

### 3. QLoRA 训练不收敛
- 原因：LoRA rank 太低或学习率太高
- 解决：增大 rank（8–16），降低 lr（1e-4 → 5e-5）

### 4. 前向传播 NaN
- 原因：scale 为 0（全零权重行）
- 解决：`clamp(min=1e-8)` 防止除零

---

## 思考题

1. **为什么 per-channel 量化比 per-tensor 效果更好？** 从信息论角度解释 scale 自由度对量化误差的影响。

2. **STE 的梯度近似是否合理？** 当量化步长较大时，忽略 quantize 操作的梯度会导致什么后果？有没有更好的替代方案（如 BQSG、Straight-Through with learned scale）？

3. **GPTQ 的 act-order 为什么重要？** 如果不按重要性顺序量化，最先量化的通道会对后续通道产生什么影响？

4. **NF4 codebook 为什么不是均匀分布？** 与均匀 4-bit（[-7/8, -5/8, ..., 7/8]）相比，基于正态分位数的 codebook 在统计上有什么优势？

5. **QLoRA 的 4-bit base + fp32 LoRA 混合精度设计有什么工程意义？** 如果 LoRA 也用 int8 存储，会带来什么挑战？

6. **Simulated quantization（本实现）vs 真实 int8 matmul 有什么差距？** 在支持 INT8 的 GPU（如 A100）上，如何修改代码以利用硬件加速？

7. **如果模型有 outlier 权重（个别元素绝对值远大于其他），会对 PTQ 造成什么影响？** 提出一种简单的 outlier clipping 策略。

---

## 文件说明

| 文件 | 功能 |
|------|------|
| `quant_utils.py` | 量化核心工具：int8/NF4 量化反量化、存储统计、QuantLinear/FakeQuantLinear/NF4Linear |
| `quantize_ptq.py` | PTQ 脚本：替换线性层，评估 PPL/存储/速度 |
| `quantize_qat.py` | QAT 脚本：STE 微调，对比训练前后 PPL |
| `gptq_lite.py` | GPTQ-lite 脚本：完整 Hessian 逆 + 列级误差补偿 |
| `qlora_nf4.py` | QLoRA 脚本：NF4 base + LoRA 微调 |
| `benchmark.py` | 四方法对比基准测试 |
| `_step11.py` | 通过 importlib 加载 step11 模块（避免 pytest 冲突） |
| `requirements.txt` | torch / numpy |
| `results/` | 各脚本的实测 JSON（ptq/qat/gptq/qlora/benchmark） |

---

## 下一步

完成 Step 15 后，你可以继续学习：
- **Step 16**：评估体系（统一复评预训练/对齐/量化，输出 report）
- **Step 17**：推理与服务（KV cache、GQA、continuous batching、投机解码、FastAPI；可选 ONNX/TensorRT 导出）
- **Step 18**：MoE 架构
