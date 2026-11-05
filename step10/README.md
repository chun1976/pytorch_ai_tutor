# Step 10：Scaling Laws 缩放定律实验

通过 MNIST 代理任务 + 真实语言模型实验，复现 Kaplan / Chinchilla 缩放定律，学习如何拟合幂律曲线并计算 compute-optimal 模型配置。本步所有实验均可在 CPU 上运行。

**前置依赖**：已完成 Step 01–09，理解 Transformer 基础架构；MNIST 数据已下载（复用 Step 01–08）。

---

## 快速开始

```bash
cd step10

# 1) MNIST 代理 Scaling 实验（9 组配置，CPU 可跑）
../.env/bin/python scaling_laws.py --config minimal --epochs 3
../.env/bin/python scaling_laws.py --config default --epochs 5
../.env/bin/python scaling_laws.py --config full

# 2) 语言模型 Scaling 实验（DecoderOnlyLM，支持本地语料或 HuggingFace）
../.env/bin/python scaling_laws_lm.py --config minimal --epochs 2 --device cpu
# 可选：自动从 HuggingFace 下载 wikitext-2（需联网）
../.env/bin/python scaling_laws_lm.py --config minimal --epochs 2 --device cpu --hf-data

# 3) 幂律拟合 + Compute-Optimal 外推
../.env/bin/python fit_scaling_law.py --input results/scaling_laws_lm.json --output results/fit.json --plot
```

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `scaling_laws.py` | MNIST 代理实验：扫描模型大小 × 数据量组合，输出 val_accuracy / val_loss |
| `scaling_laws-explain.py` | 教学版（未列出，供参考） |
| `scaling_laws_lm.py` | 语言模型 Scaling 实验：DecoderOnlyLM，支持 `--hf-data` 下载 wikitext-2 |
| `fit_scaling_law.py` | 幂律拟合：对实验结果拟合 L(N,D)=aN^(-α)+bD^(-β)+L∞，输出 compute-optimal |
| `model.py` | 可缩放 Vision Transformer（MNIST 代理）+ DecoderOnlyLM（语言版）共用模型 |
| `lm_data.py` | 语言模型数据加载器 |
| `results/` | 实验结果 JSON / CSV / 拟合结果 |
| `data/` | MNIST 数据集缓存（gitignored） |
| `step-10-scaling-laws.md` | 详细教程文档 |
| `requirements.txt` | Step 10 额外依赖 |

---

## 产出

| 类型 | 路径 | gitignored？ |
|------|------|-------------|
| MNIST 代理结果 | `results/scaling_laws.json`、`results/scaling_laws.csv` | ✅（results/ 整体） |
| 语言模型结果 | `results/scaling_laws_lm.json`、`results/scaling_laws_lm.csv` | ✅ |
| 幂律拟合结果 | `results/fit.json`（由 fit_scaling_law.py 生成） | ✅ |
| 拟合图 | `results/fit_scaling_law.png` | ✅ |
| MNIST 缓存 | `data/` | ✅ |

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step10_scaling.py -q
.env/bin/python -m pytest tests/test_step10_lm_scaling.py -q
```

---

## 详细教程

📖 [step-10-scaling-laws.md](./step-10-scaling-laws.md)

---

## 常见问题

**Q1：`scaling_laws.py` 的 `--config` 参数有什么区别？**  
`minimal`：9 组配置中的最小子集（约 3 分钟）；`default`：中等规模（约 10 分钟）；`full`：完整 9 组配置（约 30 分钟，CPU）。

**Q2：`scaling_laws_lm.py --hf-data` 是什么意思？**  
默认使用本地语料（需提前准备）；加上 `--hf-data` 会自动从 HuggingFace datasets 下载 wikitext-2，无需手动准备数据。

**Q3：这些实验在 CPU 上能跑吗？需要 GPU 吗？**  
全部可以在 CPU 上运行。MNIST 代理实验和小型语言模型实验 CPU 均可完成；如需加速或运行更大配置，建议使用云端 GPU。

**Q4：`fit_scaling_law.py --plot` 生成什么？**  
生成幂律拟合效果图（PNG），展示实测 loss 与拟合曲线的对比，保存在 `results/` 目录下。
