# Step 03：Vision Transformer

在 MNIST 上训练 Vision Transformer（ViT），理解 patch 分割、位置编码、多头自注意力等核心概念。

前置依赖：Step 02（Trainer 类可复用，模型定义在 `model.py`）

---

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
source .env/bin/activate

cd step03
pip install -r requirements.txt          # 首次运行需安装依赖（含 tensorboard）

# 默认配置（15 轮，lr=1e-3，batch=256）
CUDA_VISIBLE_DEVICES="" python train_transformer.py

# 自定义参数
CUDA_VISIBLE_DEVICES="" python train_transformer.py --epochs 15 --lr 1e-3 --batch-size 256
```

预期输出：每轮打印 loss / accuracy，最终打印最佳准确率（~98%）。模型架构：`patch_size=7, d_model=384, num_heads=8, num_layers=6`。

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `train_transformer.py` | 主入口：ViT 模型实例化 + Trainer 训练循环 |
| `model.py` | `VisionTransformer` 类（patch embedding + Transformer encoder + MLP head） |
| `utils.py` | `Trainer` 类（同 Step 02，支持 checkpoint + TensorBoard） |
| `train_transformer.py-explain.py` | 带中文注释的主入口教学版 |
| `model.py-explain.py` | 带中文注释的 ViT 模型教学版 |
| `requirements.txt` | 依赖清单（torch / torchvision / tensorboard） |
| `step-03-vision-transformer.md` | 详细中文教程 |
| `data/` | MNIST 数据集（共享 Step 01 缓存） |
| `checkpoints/` | 运行时生成，存放 `latest.pt` / `best.pt` |

---

## 产出

| 类型 | 位置 |
|------|------|
| 最新检查点 | `checkpoints/latest.pt`（每轮覆盖） |
| 最佳检查点 | `checkpoints/best.pt`（准确率提升时更新，约 156 MB） |
| TensorBoard 日志 | `runs/`（命令：`tensorboard --logdir=runs`） |
| 数据集缓存 | `data/MNIST/` |

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step03_vit.py -q
```

---

## 详细教程

参见本目录下的 `step-03-vision-transformer.md`。

---

## 常见问题

**Q：ViT 在 MNIST 上训练很慢？**  
MNIST 图像仅 28×28，ViT 参数量较大（~3M）；CPU 模式下每轮约数秒，GPU 模式下更快。

**Q：显存不足？**  
减小 `--batch-size`（如改为 128），或用 `CUDA_VISIBLE_DEVICES=""` 强制 CPU。

**Q：准确率不升反降？**  
检查学习率；默认 `1e-3` 对 ViT 偏大时可尝试 `5e-4`。

**Q：TensorBoard 看不到图？**  
确认日志目录：`tensorboard --logdir=runs`（与 Step 02 相同）。
