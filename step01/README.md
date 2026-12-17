# Step 01：MLP + MNIST

从零实现多层感知机（MLP），理解 PyTorch 核心训练闭环：前向传播 → 损失计算 → 反向传播 → 参数更新。

前置依赖：无（本步骤独立，仅依赖 `.env` 虚拟环境中的 torch / torchvision / matplotlib）

---

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
source .env/bin/activate

cd step01
pip install -r requirements.txt          # 首次运行需安装依赖

# 默认配置（15 轮，lr=1e-3，batch=64）
CUDA_VISIBLE_DEVICES="" python mlp_tutorial.py

# 自定义参数
CUDA_VISIBLE_DEVICES="" python mlp_tutorial.py --epochs 15 --lr 1e-3 --batch-size 64
```

预期输出：每轮打印当前 loss / accuracy，最后输出最佳测试准确率（>97%）及模型保存路径。

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `mlp_tutorial.py` | 主教程脚本：完整训练流程（含 argparse） |
| `mlp.py` | 独立小实验（2 维合成数据 + SGD + 曲线可视化），不被 tutorial 导入 |
| `mlp_tutorial.py-explain.py` | 带详细中文注释的教学版，辅助理解 |
| `requirements.txt` | 依赖清单（torch / torchvision / matplotlib / numpy） |
| `data/` | MNIST 数据集（首次运行自动下载） |

---

## 产出

| 类型 | 位置 |
|------|------|
| 最佳模型 | `checkpoints/best_mlp.pth` |
| 数据集缓存 | `data/MNIST/` |

> 注：本步骤不生成 TensorBoard 日志。

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step01_mlp.py -q
```

---

## 详细教程

见 [step-01-mlp.md](step-01-mlp.md)（目标、代码走读、运行输出、常见坑）。

---

## 常见问题

**Q：MNIST 数据下载失败？**  
确保网络通畅；数据会下载到 `step01/data/MNIST/`，若中断可删除该目录后重试。

**Q：显存不足 / CUDA OOM？**  
降低 `--batch-size`（如改为 32），或加 `CUDA_VISIBLE_DEVICES=""` 强制 CPU 运行。

**Q：准确率只有 ~10%？**  
检查是否漏掉了 `Normalize((0.1307,), (0.3081,))`——未归一化会导致收敛极慢。

**Q：`import matplotlib` 报错？**  
运行 `pip install -r requirements.txt` 安装依赖。

---

---

## 数学视角

原理、推导、几何与来源见 [docs/math/01-mlp-decision-boundary.md](../docs/math/01-mlp-decision-boundary.md)。
