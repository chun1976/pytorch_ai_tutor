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
- `model.py` — 大 ViT 模型（统一模型定义，所有训练脚本共用）
