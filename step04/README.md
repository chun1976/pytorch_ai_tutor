# Step 04：图像预处理与数据增强

系统演示 `torchvision.transforms` 常用操作（几何变换、颜色变换、标准化），并通过 CIFAR-10 对比不同增强策略的效果。

前置依赖：无（本步骤独立，数据为 CIFAR-10）

---

## 快速开始

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
source .env/bin/activate

cd step04
pip install -r requirements.txt          # 首次运行需安装依赖（pillow / numpy）

# ① 变换演示（无 argparse，直接运行）
CUDA_VISIBLE_DEVICES="" python transform_demo.py

# ② 数据增强 Pipeline 演示（CIFAR-10 训练）
CUDA_VISIBLE_DEVICES="" python data_augmentation.py --epochs 5 --batch-size 128 --lr 1e-3

# ③ 增强策略对比（CIFAR-10，多组实验）
CUDA_VISIBLE_DEVICES="" python compare_augmentation.py --epochs 10 --batch-size 256 --lr 1e-3

# ④ CIFAR-10 分析基准
CUDA_VISIBLE_DEVICES="" python analyze_cifar10.py --epochs 20 --batch-size 128
```

预期输出：
- `transform_demo.py`：打印各类变换的输入/输出形状和统计量
- `data_augmentation.py`：每轮 loss/accuracy，保存 `checkpoints/best_aug.pth`
- `compare_augmentation.py`：多组增强策略的准确率对比
- `analyze_cifar10.py`：CIFAR-10 基础 benchmark 结果

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `transform_demo.py` | 变换演示脚本（ToTensor/Normalize/裁剪/翻转/旋转/颜色） |
| `transform_demo.py-explain.py` | 带中文注释的教学版 |
| `data_augmentation.py` | CIFAR-10 增强 Pipeline 训练入口 |
| `data_augmentation.py-explain.py` | 带中文注释的增强训练教学版 |
| `compare_augmentation.py` | 多组增强策略对比实验 |
| `analyze_cifar10.py` | CIFAR-10 分析基准脚本 |
| `requirements.txt` | 依赖清单（torch / torchvision / pillow / numpy） |
| `step-04.md` | 详细中文教程 |
| `transforms.md` | transforms 参考文档 |
| `readme.md` | 遗留文件（早期版本诊断记录，可忽略） |
| `data/` | CIFAR-10 数据集（首次运行自动下载） |
| `checkpoints/` | 运行时生成，`data_augmentation.py` 输出 `best_aug.pth` |

---

## 产出

| 类型 | 位置 |
|------|------|
| 最佳模型（增强训练） | `checkpoints/best_aug.pth` |
| 数据集缓存 | `data/cifar-10-batches-py/` |

> 注：本步骤各脚本均不生成 TensorBoard 日志。

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step04_transforms.py -q
```

---

## 详细教程

参见本目录下的 `step-04.md`。

---

## 常见问题

**Q：CIFAR-10 数据下载失败？**  
确保网络通畅；数据会下载到 `step04/data/cifar-10-batches-py/`，若中断可删除后重试。

**Q：ColorJitter 对 MNIST 无效？**  
MNIST 是单通道灰度图，`ColorJitter` 仅对 RGB 图有效；本步骤演示时使用随机生成的 RGB 图。

**Q：`transform_demo.py` 没有 `--help`？**
该脚本为纯演示脚本，无 argparse；直接运行即可看到输出。

**Q：`readme.md` 是什么？**  
遗留的诊断记录文件（ViT 不收敛问题分析），非教程文档；以 `step-04.md` 为准。
