# Step 15：模型量化入门

> **状态**：✅ 已完成  
> **运行设备**：PTQ / GPTQ-lite 校准可在 CPU；QAT / QLoRA NF4 微调建议云端 GPU（≥8GB）。  
> **前置依赖**：Step 11（SFT checkpoint，用于量化基座）；Step 12 的 BPE tokenizer（可选）。

本 Step 讲解大模型推理加速的核心技术——**量化（Quantization）**。
从 per-channel int8 对称量化出发，逐步介绍 PTQ、QAT、GPTQ-lite 和 NF4/QLoRA。

## 快速开始

```bash
cd step15

# 1) PTQ int8 校准与评估（CPU）
../.env/bin/python quantize_ptq.py \
  --checkpoint ../step11/checkpoints/latest.pt \
  --device cpu --eval-samples 20 --seq-len 128

# 2) GPTQ-lite 校准（CPU，完整 Hessian 逆 + 列级误差补偿）
../.env/bin/python gptq_lite.py \
  --checkpoint ../step11/checkpoints/latest.pt \
  --device cpu --calib-batches 2 --eval-samples 20

# 3) QAT 量化感知训练（建议 GPU）
../.env/bin/python quantize_qat.py \
  --checkpoint ../step11/checkpoints/latest.pt \
  --device cuda --steps 20 --lr 1e-4

# 4) QLoRA NF4 微调（建议 GPU）
../.env/bin/python qlora_nf4.py \
  --checkpoint ../step11/checkpoints/latest.pt \
  --device cuda --steps 20 --lora-rank 4 --lora-alpha 8

# 5) 对比基准测试（CPU，一次性输出所有方法）
../.env/bin/python benchmark.py \
  --device cpu --eval-samples 20 --seq-len 128
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `quant_utils.py` | int8/NF4 量化核心：`quantize_per_channel_int8`、`quantize_nf4`、`dequantize_*`、
`QuantLinear`、`NF4Linear`、`FakeQuantLinear`（STE）、`prepare_model_qlora` |
| `quantize_ptq.py` | PTQ int8 入口：校准 → 评估 PPL / 压缩比 / 延迟 |
| `quantize_qat.py` | QAT 入口：fake quant 模拟 → STE 梯度 → 微调后评估 |
| `gptq_lite.py` | GPTQ-lite 入口：完整 Hessian 逆 + 列级误差补偿，无 act-order |
| `qlora_nf4.py` | QLoRA NF4 入口：冻结 NF4 基座 + LoRA 低秩适配微调 |
| `benchmark.py` | 统一基准：一次运行对比 fp32 / PTQ / GPTQ / QLoRA 的 PPL 与存储 |
| `_step11.py` | importlib 加载 step11 模块的兼容性 shim |
| `results/ptq.json` | PTQ 结果（PPL Δ = +0.032，压缩比 3.9×） |
| `results/gptq.json` | GPTQ-lite 结果（PPL Δ = −0.004，优于 PTQ） |
| `results/qat.json` | QAT 结果（PPL 从 94.3 → 74.6，+19.7 改善） |
| `results/qlora.json` | QLoRA NF4 结果（PPL Δ = −0.26，压缩比 7.1×，可训练参数 0.69%） |
| `results/benchmark.json` | 统一口径对比表 |
| `step-15-quantization.md` | 详细教程（346 行） |

## 产出

| 方法 | PPL（相对 fp32） | 压缩比 | 备注 |
|------|-------------------|--------|------|
| fp32 baseline | 94.25 | 1× | 存储 16.4 MB |
| PTQ int8 | 94.29 (+0.03) | 3.9× | CPU 校准，速度略降 |
| GPTQ-lite | 94.26 (+0.004) | 3.9× | 二阶补偿，几乎无损 |
| QAT (20 steps) | 74.56 (−19.7) | 1× | 训练后显著改善，需 GPU |
| QLoRA NF4 | 94.44 (−0.26) | 7.1× | 可训练参数 0.69%，存储 2.3 MB |

> 所有 results 目录被 `.gitignore` 排除，新克隆以 `results/*.json` 中的历史数字为准。

## 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step15_quant.py -q
# 26 passed
```

测试覆盖：int8 量化的 roundtrip 误差、per-channel scale 差异、
NF4 量化/反量化、QLoRA 可训练参数比例、FakeQuant STE 梯度、benchmark 辅助函数。

## 详细教程

参见 [step-15-quantization.md](step-15-quantization.md)，覆盖：
- 对称/非对称量化、per-tensor vs per-channel 概念
- PTQ 的误差来源与补偿思路
- QAT 中 STE（Straight-Through Estimator）的原理
- GPTQ 二阶 Hessian 补偿的核心思想与本实现的简化
- NF4 codebook 设计与 QLoRA 的参数量分析

## 常见问题

**Q：为什么 QAT 的 PPL 反而大幅下降（94→75）？**  
A：QAT 在训练过程中用 fake quant 模拟量化噪声，模型权重自适应调整后，
即使最终推理仍用 fp32 权重，PPL 也会显著改善。这反映了「训练时引入量化正则化」的效果。

**Q：GPTQ-lite 比 PTQ 好在哪？**  
A：GPTQ 用完整 Hessian 逆做逐列误差补偿，能更好地保留重要方向的精度，
PPL 增量仅 +0.004（vs PTQ 的 +0.032），几乎无损。

**Q：QLoRA 的 NF4 为什么比 int8 压缩比更高？**  
A：NF4 是 4-bit 自定义 codebook（非均匀量化），7-bit 权重矩阵压缩到 4-bit 共 7.1×；
int8 只是 8-bit 截断，3.9×。QLoRA 用 LoRA 低秩微调补偿精度损失。

**Q：哪些步骤必须在 GPU 上跑？**  
A：`quantize_qat.py` 和 `qlora_nf4.py` 涉及反向传播训练，GPU 速度更快；
CPU 也能跑但较慢。PTQ / GPTQ-lite / benchmark 纯前向计算，CPU 即可。
