# PyTorch AI 教程项目 (torch-ai-tutor)

一个完整的 PyTorch 深度学习教程项目，从零基础到高级 AI 工程师的系统性学习路径。

## 📚 项目简介

本项目提供**可执行、可验证、可量化**的 AI 学习路径，通过 9+ 渐进式代码步骤 + 36 步完整路线图，帮助学习者逐步掌握 PyTorch 和深度学习核心技能。

### 核心特点

- **渐进式学习**：从 MLP 到 Vision Transformer，每步独立完整
- **工程化实践**：理论 + 可运行代码 + 训练框架
- **实战导向**：包含运动检测等真实应用场景
- **完整路线图**：36 步详细任务分解，可直接作为待办清单

### 🎯 学习路径概览

| 阶段 | 周期 | 内容 |
|------|------|------|
| 初级 → 中级 | 6-12 个月 | Step 01-09：MLP → ViT → 分布式训练 → 数据工程 |
| 中级 → 高级 | 12-24 个月 | Transformer 深入、大模型训练（SFT/RLHF）、Diffusion、多模态 |
| 高级科学家 | 2-5 年 | 架构创新、理论融合、大规模系统 |

> 完整路线图和 36 步详细任务分解详见 [完整成长路径](ai%20grow%20path.md)

### 📁 项目结构

```
torch-ai-tutor/
├── step01~step09/             # 9 个渐进式学习步骤（代码 + 教程）
├── action/                    # 实战项目：运动检测
├── ai grow path.md            # 📖 完整 AI 成长路径（36 步路线图）
├── ai训练相关的数据结构和算法.md  # 📖 PyTorch 核心技术参考
├── ai训练-torchvision.transforms .md
└── ai训练-归一化.md
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 1.10+
- CUDA（可选）

### 安装

```bash
pip install torch torchvision tensorboard
pip install ultralytics opencv-python Pillow
```

### 运行示例

```bash
# Step 1: MLP 训练
cd step01 && python step1_mnist.py

# Step 2: 模块化训练框架
cd step02 && python train.py --batch-size 128 --epochs 10 --lr 0.001

# Step 3: Vision Transformer
cd step03 && python train_transformer.py

# 实战：运动检测
cd action && python motion_detector.py --mode frame_diff
```

## 📖 文档导航

| 文档 | 说明 |
|------|------|
| [完整成长路径](ai%20grow%20path.md) | 36 步详细路线图、三级任务分解、工程化项目推荐 |
| [PyTorch 数据结构与算法](ai训练相关的数据结构和算法.md) | Tensor、Autograd、nn.Module、优化器等核心技术参考 |
| 各 step 目录下的 `.md` 文件 | 每个步骤的详细教程文档 |

## 🔧 技术栈

PyTorch · torchvision · OpenCV · YOLO · TensorBoard

## 🤝 贡献

欢迎提交 Issue 和 Pull Request。

## 📄 许可证

本项目仅供学习使用。
