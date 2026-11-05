# Step 06：PyTorch 核心机制（Autograd / Hook / 调度器）

> 前置依赖：完成 Step 05。本步深入 PyTorch 内部：autograd 计算图、gradient hook、学习率调度器（Cosine/Step/LRScheduler），以及 OOP 重构后的完整训练框架。需要 MNIST 数据集（`./data/`）。

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor

source .env/bin/activate

# 使用默认配置（Config dataclass）训练
cd step06 && ../.env/bin/python main.py --epochs 5

# 自定义模型超参（注意 d-model 需被 num-heads 整除）
../.env/bin/python main.py --d-model 256 --num-heads 8 --num-layers 4 --dropout 0.2

# 查看所有可用参数
../.env/bin/python main.py --help
```

## 文件说明

| 文件 | 用途 |
|------|------|
| `main.py` | 主入口，解析 argparse 参数，组装 Config → DataManager → Model → Trainer |
| `main.py-explain.py` | 教学注释版 |
| `config.py` | `@dataclass Config`，集中管理所有超参数默认值 |
| `config.py-explain.py` | Config 注释版 |
| `model.py` | VisionTransformer 模型定义（含 LayerNorm、Dropout） |
| `train.py` | `ViTTrainer` 类：训练循环、TensorBoard 日志、checkpoint 保存 |
| `datamanager.py` | `MNISTDataManager`：数据加载、Transform 组装 |
| `step06.py` | 独立教学脚本（不依赖 main.py，适合 Colab 运行） |
| `core_mechanics.py` | Autograd 核心机制演示（gradient hook、requires_grad 追踪） |
| `core_mechanics.py-explain.py` | 核心机制注释版 |
| `requirements.txt` | 依赖声明 |
| `step6.md` | 详细教程 |
| `step-06-精简教学版-简单易学.md` | 精简版教程 |

## 产出

- **Checkpoints**：`checkpoints/latest.pt`、`checkpoints/best.pt`
- **TensorBoard 日志**：`runs/`（TensorBoard 默认目录）
- **MNIST 数据**：`data/MNIST/`

## 测试

```bash
.env/bin/python -m pytest tests/test_step06_core.py -q
```

覆盖 Config 默认值/覆写/print_info、VisionTransformer 前向形状、单样本推理。

## 详细教程

- 完整教程：[step6.md](step6.md)
- 精简版：[step-06-精简教学版-简单易学.md](step-06-精简教学版-简单易学.md)

## 常见问题

**Q: 为什么 main.py 比 step06.py 更推荐？**
A: `main.py` 是模块化 OOP 版本，所有超参数通过 `Config` 统一管理；`step06.py` 是单文件教学版，适合快速理解但不适合工程复用。

**Q: `core_mechanics.py` 能单独运行吗？**
A: 可以。它是独立的 autograd 演示脚本，展示 `register_hook`、`torch.autograd.grad`、学习率调度器的内部行为，无 MNIST 数据依赖。

**Q: d-model 不是 num-heads 的整数倍时会怎样？**
A: `MultiHeadAttention.__init__` 中的 `assert d_model % num_heads == 0` 会抛出异常，提示调整参数。

**Q: 这个 step 有 GPU 要求吗？**
A: 无强制要求。`Config.device` 自动检测 CUDA，CPU 上所有机制（autograd/hook/scheduler）均正常工作。
