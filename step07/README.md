# Step 07：分布式数据并行训练（DDP）

> 前置依赖：完成 Step 06。本步引入 `torch.distributed` 实现单机多卡训练：`DistributedSampler`、`DistributedDataParallel`、rank-0 日志/Checkpoint 守卫。需要 MNIST 数据集（`./data/`）和 NCCL 后端（CUDA GPU）。

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor

source .env/bin/activate

# ── 单卡调试（CPU 或单 GPU，无需 torchrun）──
cd step07 && ../.env/bin/python train.py --epochs 5

# ── DDP 单机双卡（推荐，需要 2 块以上 GPU）──
torchrun --standalone --nproc_per_node=2 train_ddp.py --epochs 10 --batch-size 256
# 或用 train.py（统一入口，自动检测 DDP 环境）：
torchrun --standalone --nproc_per_node=2 train.py --epochs 10

# ── 多卡扩展 ──
torchrun --standalone --nproc_per_node=4 train.py --epochs 10
```

> **注意**：`train_ddp.py` 是早期独立 DDP 脚本，必须用 `torchrun` 启动；`train.py` 是统一入口，同时支持单卡（`python train.py`）和多卡（`torchrun`）模式。

无 GPU 时，`train.py` 可单进程在 CPU 上运行（仅用于调试，无法体验 DDP 通信）。

## 文件说明

| 文件 | 用途 |
|------|------|
| `train.py` | **统一入口**：自动检测 DDP 环境，支持单卡和多卡两种模式 |
| `train_ddp.py` | 早期独立 DDP 脚本（必须用 `torchrun` 启动） |
| `train_ddp.py-explain.py` | `train_ddp.py` 的中文注释版 |
| `model.py` | VisionTransformer 模型（与 Step 06 相同架构） |
| `trainer_ddp.py` | `DDPTrainer` 类：rank-0 守卫、checkpoint 保存、分布式训练循环 |
| `config.py` | `@dataclass Config`（继承 Step 06 配置） |
| `datamanager.py` | `MNISTDataLoader`：支持 `DistributedSampler` |
| `requirements.txt` | 依赖声明（无额外依赖） |
| `step-07-DDP.md` | 详细教程 |

## 产出

- **Checkpoints**：`checkpoints/latest.pt`、`checkpoints/best.pt`（仅 rank 0 写入）
- **DDP 专属 Checkpoints**：`checkpoints/latest_ddp.pth`、`checkpoints/best_ddp.pth`（由 `train_ddp.py` 写入）
- **MNIST 数据**：`data/MNIST/`

## 测试

```bash
.env/bin/python -m pytest tests/test_step07_ddp.py -q
```

覆盖 VisionTransformer 前向形状、确定性行为（无 DDP 通信），**不包含实际分布式执行测试**（需 `torchrun` 环境）。

## 详细教程

见 [step-07-DDP.md](step-07-DDP.md)。

## 常见问题

**Q: 为什么必须用 `torchrun` 而不是 `python` 启动 DDP？**
A: `torchrun` 负责初始化 `RANK`、`WORLD_SIZE`、`LOCAL_RANK` 等环境变量，并启动多个进程。直接用 `python` 运行缺少这些变量，DDP 组件无法正常工作。

**Q: 端口冲突怎么办？**
A: `torchrun --standalone` 默认使用端口 29500。若被占用，可指定：`torchrun --standalone --master_port=29501 --nproc_per_node=2 train.py`。

**Q: 只有 1 块 GPU 可以运行 DDP 吗？**
A: 可以。`--nproc_per_node=1` 等同于单卡训练，但代码路径走 DDP，适合后续扩展到多卡。

**Q: CPU 模式下 DDP 能用吗？**
A: DDP 的 NCCL 后端需要 CUDA。CPU 模式下只能使用 `train.py` 的单卡模式（`python train.py`），跳过 DDP 初始化。

**Q: `train.py` 和 `train_ddp.py` 应该用哪个？**
A: 推荐使用 `train.py`（统一入口），它自动检测是否处于 DDP 环境并分支处理。`train_ddp.py` 保留作历史参考。

---

## GPU 实测（Kaggle T4×2，2026-12-16）

- 环境：`torchrun --nnodes=1 --nproc_per_node=2`，NCCL，`world_size=2`；
- 结果：2 个 epoch，Train Acc 94.9%，**best Test Acc 95.10%**；
- 修掉的三处代码问题：`MASTER_PORT` 硬编码 `localhost:12357`（覆盖 torchrun 导致 TCPStore 超时）、
  `checkpoints/` 目录未创建、两个 rank 同时下载 MNIST 导致存档损坏（改为 rank0 下载 + barrier）。
