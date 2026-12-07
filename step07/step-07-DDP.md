# Step 07：分布式数据并行训练（DDP）

## 学习目标

- 理解分布式训练的基本原理
- 掌握 PyTorch DDP 的使用方式
- 学会多卡数据划分和同步
- 理解 `torchrun` 启动方式

## 核心概念

### 什么是 DDP？

DDP（DistributedDataParallel）是 PyTorch 的官方分布式训练方案。每张 GPU 运行一个独立进程，各自持有模型的完整副本，每步梯度同步后更新参数。

```
GPU 0 (Rank 0) ──┐
                  ├── NCCL 通信 ── 梯度同步 ── 参数更新
GPU 1 (Rank 1) ──┘
```

### 关键组件

| 组件 | 作用 |
|------|------|
| `init_process_group` | 初始化分布式进程组 |
| `DistributedSampler` | 多卡数据采样，确保不重复 |
| `DistributedDataParallel` | 自动梯度同步的模型包装器 |
| `torchrun` | 启动分布式训练的 launcher |

## 使用方式

### 1. 单卡训练（基准）

```bash
python train.py --epochs 10
```

### 2. 多卡训练（DDP）

```bash
# 2 张 GPU
torchrun --standalone --nproc_per_node=2 train.py --epochs 10

# 4 张 GPU
torchrun --standalone --nproc_per_node=4 train.py --epochs 10
```

### 3. 跨节点训练

```bash
# 节点 0
torchrun --nproc_per_node=2 --nnodes=2 --node_rank=0 \
    --master_addr="192.168.1.100" --master_port=12357 train.py

# 节点 1
torchrun --nproc_per_node=2 --nnodes=2 --node_rank=1 \
    --master_addr="192.168.1.100" --master_port=12357 train.py
```

## 代码结构

```
step07/
├── config.py              # 配置类 (Config, DDP 参数)
├── model.py               # VisionTransformer 模型定义
├── datamanager.py         # 数据加载 + DistributedSampler
├── trainer_ddp.py         # DDP Trainer 类 (训练循环, checkpoint)
├── train.py               # 统一入口点 (DDP + 单卡模式)
└── step-07-DDP.md         # 本教程文档
```

### train.py 工作流程

```
train.py
├── 检测 RANK 环境变量
├── DDP 模式:
│   ├── setup_ddp()          # init_process_group
│   ├── get_train_test_loaders()  # DistributedSampler
│   ├── VisionTransformer    # 模型定义
│   ├── DistributedDataParallel  # 包装模型
│   └── DDPTrainer.run()     # 训练循环
├── 单卡模式:
│   ├── MNISTDataLoader      # 普通 DataLoader
│   ├── VisionTransformer    # 模型定义
│   └── DDPTrainer.run()     # 训练循环 (无 DDP)
└── cleanup_ddp()            # 清理进程组
```

## 关键 API 详解

### DistributedSampler

```python
train_sampler = DistributedSampler(
    train_set,
    num_replicas=world_size,  # 总进程数
    rank=rank,                # 当前进程号
)
```

每个进程只拿 1/world_size 的数据，保证不重复、全覆盖。

### DDP 包装

```python
model = VisionTransformer(...)
model = DistributedDataParallel(model, device_ids=[rank])
```

DDP 会在 `backward()` 时自动对所有卡的梯度做 AllReduce 同步。

### 保存模型

```python
# DDP 包装后的模型需要用 .module 访问原始模型
torch.save(model.module.state_dict(), "checkpoint.pth")
```

## 性能对比

| 方式 | 加速比 | 适用场景 |
|------|--------|----------|
| 单卡 | 1x | 小模型 / 单卡显存足够 |
| 2 卡 DDP | ~1.8x | 中等模型 |
| 4 卡 DDP | ~3.2x | 大模型 / 需要更大 batch |
| 8 卡 DDP | ~5-6x | 超大模型 |

> 注意：由于通信开销，加速比通常略低于线性。

## 常见问题

### Q1: 为什么不能用 `python` 直接运行 DDP 脚本？

DDP 需要 `torchrun` 来设置环境变量（RANK, WORLD_SIZE 等）。直接运行只会启动一个进程，无法利用多卡。

### Q2: 如何调试 DDP？

```bash
# 限制为 1 卡调试
torchrun --standalone --nproc_per_node=1 train.py
```

### Q3: DDP 和 FSDP 有什么区别？

| | DDP | FSDP |
|---|-----|------|
| 显存占用 | 每卡完整模型 | 参数分片存储 |
| 通信开销 | 每步梯度同步 | 按需通信 |
| 适用场景 | 中小模型 | 超大模型（LLM） |

## 下一步

- **Step 08**：进阶训练技术（AMP 混合精度、FSDP、DeepSpeed）
- **Step 09**：数据工程（Tokenizer、去重、混合训练）

---

## 数学视角：数据并行是"算力线性、通信超线性"

![ddp](../docs/figures/08-ddp-scaling.png)

- **原理**：每步做一次 ring all-reduce，代价约 `2(N−1)/N · S/B`（`S` 梯度字节，`B` 带宽），加 `log N` 次延迟。
- **几何**：步时 = 计算/N + 通信；通信项随 N 单调上升且不下降，所以加速比一定**早于线性饱和**。
- **应用**：`train_ddp.py`；调参时优先减梯度通信（bf16 梯度、梯度压缩、ZeRO）。
- **边界**：图里的带宽/延迟是示意值，真实机器要用 `nvidia-smi`/NCCL 日志代入同一公式。
