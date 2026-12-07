# Step 08：大规模训练工程化

当单卡显存不足以容纳完整模型时，需要**模型并行、数据并行、ZeRO 分片**等工程手段。

---

## 一、三种核心优化技术

### 1. AMP 混合精度（最基础）

用 FP16 做大部分计算，FP32 做累积。显存减半，速度提升 2-3x。

```python
import torch.cuda.amp as amp

scaler = amp.GradScaler()

with amp.autocast():
    output = model(data)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**适用场景**：有 GPU 的所有用户。**第一步必做。**

### 2. FSDP 原生分片（PyTorch 原生）

将模型参数、梯度、优化器状态在多个 GPU 间分片。

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD)
```

**适用场景**：多卡训练，显存不足。

### 3. DeepSpeed ZeRO

DeepSpeed 的 ZeRO 实现，支持 CPU offloading。

```bash
deepspeed train-deepspeed.py --zero-stage 3
```

**适用场景**：大规模训练，需要 ZeRO-3 参数分片。

---

## 二、技术对比

| 技术 | 显存节省 | 速度影响 | 复杂度 |
|------|---------|---------|--------|
| AMP | 2x | +50-100% | 低 |
| FSDP | 2-4x | -20-30% | 中 |
| ZeRO-2 | 2-3x | -10-20% | 中 |
| ZeRO-3 | 3-6x | -30-50% | 高 |
| ZeRO-3 + CPU Offload | 7x+ | -60-70% | 高 |

---

## 三、相关文件

- `train-amp.py` — 混合精度训练
- `train-fsdp.py` — FSDP 分片训练（需 torchrun 启动）
- `train-deepspeed.py` — DeepSpeed ZeRO 训练

---

## 四、LLaMA 风格 1B-2B 模型

Step 08 新增 LLaMA 风格解码器模型，展示现代大语言模型的核心架构组件。

### 模型架构

```
LLaMA Architecture:
┌─────────────────────────────────────────┐
│ Token Embedding (vocab_size × n_embd)    │
├─────────────────────────────────────────┤
│ Transformer Blocks (n_layers):           │
│   ├── Pre-Norm (RMSNorm)                 │
│   ├── Grouped-Query Attention            │
│   │   ├── RoPE Positional Encoding       │
│   │   └── Scaled Dot-Product Attention  │
│   ├── Pre-Norm (RMSNorm)                 │
│   └── SwiGLU Feed-Forward               │
├─────────────────────────────────────────┤
│ RMSNorm → Linear Head                   │
└─────────────────────────────────────────┘
```

### 关键组件

| 组件 | 说明 | 优势 |
|------|------|------|
| **RMSNorm** | Root Mean Square LayerNorm | 比 LayerNorm 更稳定、更快 |
| **SwiGLU** | Swish-Gated Linear Unit | 比标准 FFN 性能更好 |
| **RoPE** | Rotary Positional Embeddings | 外推能力强 |
| **GQA** | Grouped-Query Attention | 减少 KV 头数量，加速推理 |

### 配置示例

```python
from model_llama import LLaMA, llama_config_1b, llama_config_2b

# ~1B 参数配置
cfg_1b = llama_config_1b()
# n_layers=24, n_embd=2048, n_heads=16, n_kv_heads=8

# ~2B 参数配置
cfg_2b = llama_config_2b()
# n_layers=32, n_embd=2560, n_heads=16, n_kv_heads=8
```

### 参数规模对比

| 配置 | n_layers | n_embd | n_heads | n_kv_heads | 参数量 |
|------|----------|--------|---------|------------|--------|
| ~1B | 24 | 2048 | 16 | 8 | ~1.0B |
| ~2B | 32 | 2560 | 16 | 8 | ~2.0B |

### 运行基准测试

```bash
cd step08 && python benchmark_comparison.py --device cuda --mode all
```

### 相关文件

- `model_llama.py` — LLaMA 模型实现（SwiGLU + RMSNorm + RoPE + GQA）
- `benchmark_comparison.py` — AMP/DDP 基准测试
- `train-amp.py` — 混合精度训练（使用 LLaMA 模型）
- `train-deepspeed.py` — DeepSpeed 训练（参考注释使用 LLaMA）
- `train-fsdp.py` — FSDP 训练（参考注释使用 LLaMA）
- `model.py` — 大 ViT 模型（统一模型定义，所有训练脚本共用）

---

## 数学视角：显存账本

![budget](../docs/figures/13-memory-budget.png)

| 项 | 量级 | 说明 |
|---|---|---|
| 权重 | `2P` 字节（bf16） | fsdp 分片后每卡 `2P/N` |
| 梯度 | `2P` 字节（bf16） | 与权重量级相同 |
| 优化器状态 | `8P` 字节（Adam，fp32 m+v） | 最容易忽视的一项 |
| 激活 | `≈ k·B·T·d·L` | 与 batch、序列长度成正比 |

- **几何**：柱状图里权重只占一半，Adam 状态和激活常常才是 OOM 主因。
- **应用**：FSDP/ZeRO 分片的是权重+梯度+优化器状态；梯度检查点换的是激活。
- **边界**：激活的 `k` 与模型结构强相关（注意力是否融合、是否重算），这里只给量级。

## 数学视角：数值范围与激活显存

![fp16](../docs/figures/15-fp16-range.png)
![batchmem](../docs/figures/16-batch-memory.png)

- **fp16 的范围**：最大 65504、最小正规数 6.1e-5。梯度小于 6e-8 直接变 0，
  所以需要 **loss scaling**；bf16 指数位与 fp32 相同，不会溢出/下溢，代价是精度低（尾数 7 位）。
- **激活显存随 batch 线性增长**：上面那张图是**实测**——在 CPU 上跑同一个小 Transformer，
  用峰值 RSS 差值拟出 **22.8 MB / 样本**（`d=256, L=4, T=128`）。
- **应用**：OOM 时先降 batch 或用梯度累积；`step09/gradient_accumulation.py` 就是这条线性关系的工程解。
- **边界**：RSS 含分配器碎片，测得的是上界；GPU 上还要叠加显存池预留。
