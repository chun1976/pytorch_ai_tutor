# Step 05：Transformer 高级优化（FlashAttention + RoPE）

> 前置依赖：完成 Step 03 ViT 基础训练。本步在上一版 ViT 上引入 LayerNorm 替换 BatchNorm、RoPE 旋转位置编码，以及可选的 FlashAttention 加速。需要 MNIST 数据集（`./data/`）。

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor

# 激活虚拟环境
source .env/bin/activate

# 单卡训练（默认 CPU，RoPE 关闭）
cd step05 && ../.env/bin/python train_step5.py --epochs 5

# 启用 RoPE 位置编码
../.env/bin/python train_step5.py --rope --epochs 10 --lr 5e-4
```

有 GPU 时会自动使用 CUDA。FlashAttention 为可选依赖，未安装时自动回退到标准 attention。

## 文件说明

| 文件 | 用途 |
|------|------|
| `train_step5.py` | 主训练入口，支持 `--rope` 开关 |
| `train_step5.py-explain.py` | 带中文注释的教学版（同上逻辑，不做 runnable 依赖） |
| `model_step5.py` | VisionTransformerStep5 模型定义（含 MultiHeadAttention + RoPE） |
| `model_step5.py-explain.py` | 模型注释版 |
| `utils.py` | Trainer 类、checkpoint 保存、`get_device()` |
| `ablation_step5.py` | 消融实验脚本（对比 Norm / RoPE / FA 的效果） |
| `requirements.txt` | 依赖声明（`flash-attn` 为可选） |
| `step-05.md` | 详细教程（26KB） |

## 产出

- **Checkpoints**：`checkpoints/latest.pt`、`checkpoints/best.pt`（由 `utils.py` 的 Trainer 自动写入）
- **注意力热力图**：`attention_step5.png`（`visualize_attention()` 调用后生成）
- **TensorBoard 日志**：`logs/vit_mnist/`
- **MNIST 数据**：`data/MNIST/`

## 测试

```bash
.env/bin/python -m pytest tests/test_step05_normalization.py -q
```

覆盖 MultiHeadAttention 形状验证、RoPE 位置编码正确性、VisionTransformerStep5 前向。

## 详细教程

见 [step-05.md](step-05.md)（26KB，涵盖 LayerNorm vs BatchNorm、RoPE 数学推导、FlashAttention 原理）。

## 常见问题

**Q: 为什么没有 `--device` 参数？**
A: 本步通过 `get_device()` 自动检测 CUDA，无需手动指定。

**Q: FlashAttention 不安装会报错吗？**
A: 不会。`model_step5.py` 中已做 `try/except` 兼容处理，未安装时回退标准 attention。

**Q: `ablation_step5.py` 和 `train_step5.py` 区别？**
A: `ablation_step5.py` 专门用于对比实验（关闭/开启 RoPE、标准/Flash Attention），结果写入 `logs/` 目录，方便逐项对比。

**Q: CPU 可以训练吗？**
A: 可以，但速度较慢。RoPE 和注意力机制在 CPU 上完全支持，仅 FlashAttention 在 CPU 上不可用（自动降级）。
