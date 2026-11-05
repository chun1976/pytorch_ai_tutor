# Step 08：大规模训练工程化（AMP / FSDP / DeepSpeed）

> 前置依赖：完成 Step 07。本步介绍三种大规模训练技术：**AMP 混合精度**（`torch.cuda.amp`）、**FSDP 分片并行**（`torch.distributed.fsdp`）、**DeepSpeed ZeRO**（需额外安装）。使用 LargeViT 模型（比 Step 06 的 ViT 更大），需要在有 GPU 的环境中运行。需要 MNIST 数据集（`./data/`）。

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor

source .env/bin/activate

# ── AMP 混合精度（单卡，CPU 可降级运行）──
cd step08 && ../.env/bin/python train-amp.py --epochs 5

# ── FSDP 分片并行（需要 torchrun + 多 GPU）──
torchrun --standalone --nproc_per_node=2 train-fsdp.py --epochs 5

# ── DeepSpeed ZeRO（需要 pip install deepspeed）──
deepspeed train-deepspeed.py --epochs 5 --zero-stage 2

# ── 基准对比（需要 accelerate）──
../.env/bin/python benchmark_comparison.py --mode all --steps 20
```

## 文件说明

| 文件 | 用途 | GPU 要求 |
|------|------|------|
| `train-amp.py` | AMP 混合精度训练（FP16 + GradScaler） | 推荐 CUDA，CPU 可降级 |
| `train-amp.py-explain.py` | AMP 注释版 | 同上 |
| `train-fsdp.py` | FSDP 分片并行训练 | **必须多 GPU + torchrun** |
| `train-fsdp.py-explain.py` | FSDP 注释版 | 同上 |
| `train-deepspeed.py` | DeepSpeed ZeRO-2/3 训练 | **必须安装 deepspeed** |
| `benchmark_comparison.py` | 四种模式的性能对比（baseline/amp/ddp/all） | CUDA 推荐 |
| `model.py` | LargeViT 模型定义 | 无 |
| `model_llama.py` | LLaMA 模型（可选，注释中说明如何切换） | 大显存推荐 |
| `requirements.txt` | 依赖声明（deepspeed/accelerate 为可选） | — |
| `step-08-大规模训练工程化.md` | 详细教程 | — |

## 产出

- **AMP Checkpoints**：`checkpoints/latest.pt`、`checkpoints/best.pt`
- **FSDP Checkpoints**：`checkpoints/best_fsdp.pth`、`checkpoints/latest_fsdp.pth`
- **DeepSpeed Checkpoints**：`checkpoints/ds_best.pt`（由 DeepSpeed engine 自动管理）
- **MNIST 数据**：`data/MNIST/`

## 测试

```bash
.env/bin/python -m pytest tests/test_step08_amp_fsdp.py -q
```

覆盖 LargeViT 前向形状、GradScaler 可用性、FSDP 模块导入检查。
> **注意**：FSDP 实际分布式执行测试需要多 GPU；保存逻辑使用 `FullStateDictConfig` + `StateDictType.FULL_STATE_DICT`（PyTorch 2.x 可用）。

## 详细教程

见 [step-08-大规模训练工程化.md](step-08-大规模训练工程化.md)。

## 常见问题

**Q: FSDP 脚本报 `ImportError: FullStateDictState` 怎么办？**
A: 该名称在 PyTorch 中不存在。正确写法是：
```python
from torch.distributed.fsdp import FullStateDictConfig, StateDictType
with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                         FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
    ...
```
本仓库的 `train-fsdp.py` 已改为该写法；仍需要多 GPU + `torchrun` 才能实际运行。

**Q: DeepSpeed 需要单独安装吗？**
A: 是的。`requirements.txt` 中标注为可选依赖：
```bash
pip install deepspeed
```
未安装时 `train-deepspeed.py` 会报 `ModuleNotFoundError`。

**Q: AMP 在 CPU 上会怎样？**
A: `train-amp.py` 会自动检测 CUDA 可用性。CPU 模式下 `scaler=None`，`autocast` 不生效，训练逻辑不变，仅作为流程演示。

**Q: `benchmark_comparison.py` 的 `--mode` 参数有哪些选项？**
A: `baseline`（标准 FP32）、`amp`（混合精度）、`ddp`（数据并行）、`all`（全部对比）。每个模式运行指定步数后打印耗时和显存占用。

**Q: 显存不够用怎么办？**
A: 依次尝试：① `train-amp.py`（FP16 节省约 40% 显存）；② `train-fsdp.py`（参数分片，显存需求最低）；③ 减小 `--batch-size`。
