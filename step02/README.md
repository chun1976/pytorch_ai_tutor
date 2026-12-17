# Step 02：模块化训练框架

将 Step 01 的训练逻辑拆分为可复用的 Trainer 类，支持 checkpoint 保存/恢复和 TensorBoard 可视化。

前置依赖：Step 01（MLP 模型定义不变，Trainer 在 `utils.py` 中重新封装）

---

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
source .env/bin/activate

cd step02
pip install -r requirements.txt          # 首次运行需安装依赖（含 tensorboard）

# 默认配置（10 轮，lr=1e-3，batch=128）
CUDA_VISIBLE_DEVICES="" python train.py

# 自定义参数
CUDA_VISIBLE_DEVICES="" python train.py --epochs 10 --lr 1e-3 --batch-size 128
```

预期输出：每轮打印 loss / accuracy，最终打印最佳准确率（>97%）。训练日志写入 `logs/<时间戳>/`。

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `train.py` | 主入口：argparse + 数据加载 + 训练循环 |
| `utils.py` | `Trainer` 类（checkpoint、TensorBoard、训练/测试单轮） |
| `train-explain.py` | 带中文注释的主入口教学版 |
| `utils-explain.py` | 带中文注释的 Trainer 教学版 |
| `requirements.txt` | 依赖清单（torch / torchvision / tensorboard） |
| `step-02-模块化模型训练.md` | 详细中文教程 |
| `data/` | MNIST 数据集（共享 Step 01 缓存） |
| `checkpoints/` | 运行时生成，存放 `latest.pt` / `best.pt` |

---

## 产出

| 类型 | 位置 |
|------|------|
| 最新检查点 | `checkpoints/latest.pt`（每轮覆盖） |
| 最佳检查点 | `checkpoints/best.pt`（准确率提升时更新） |
| TensorBoard 日志 | `logs/<时间戳>/`（命令：`tensorboard --logdir=logs`） |
| 数据集缓存 | `data/MNIST/` |

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step02_trainer.py -q
```

---

## 详细教程

见 [step-02-模块化模型训练.md](step-02-模块化模型训练.md)（分层边界、Trainer 内部、续训与 checkpoint 格式）。

---

## 常见问题

**Q：TensorBoard 日志找不到？**  
日志写入当前工作目录下的 `logs/<时间戳>/`，启动命令：`tensorboard --logdir=logs`。

**Q：checkpoint 加载时报错？**  
确保使用与训练时相同的模型结构；`latest.pt` 始终与当前代码兼容。

**Q：显存不足？**  
减小 `--batch-size`，或用 `CUDA_VISIBLE_DEVICES=""` 强制 CPU 训练（较慢但可用）。

**Q：重复运行会覆盖历史日志？**  
每次运行生成新的 `logs/YYYYMMDD-HHMMSS/` 子目录，历史日志不会丢失。
