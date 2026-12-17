# Step 12：GPT 预训练 + 指令微调（SFT）

从零实现完整的 GPT 预训练流水线：语料准备 → 分词器训练 → 模型预训练 → 指令微调。模型架构包含 RMSNorm、GQA（Grouped-Query Attention）、门控 SwiGLU、RoPE 位置编码，以及 z-loss 和 loss spike 回滚等训练稳定性技巧。

**前置依赖**：已完成 Step 11，熟悉 Decoder-only LM 架构；建议有 Step 09 数据工程基础。训练建议使用云端 GPU（≥8GB 显存），CPU 仅用于 smoke 验证。

---

## 快速开始

> 按顺序执行以下命令，每步依赖上一步的产出。

```bash
cd step12

# 第 1 步：准备训练语料（从本地或 HuggingFace 下载）
../.env/bin/python prepare_corpus.py --source local --chars 200000 --out-dir data
# 或从 HuggingFace 下载（需联网）
../.env/bin/python prepare_corpus.py --source hf --chars 200000 --out-dir data

# 第 2 步：训练 Tokenizer（BPE）
../.env/bin/python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json

# 第 3 步：预训练（tiny 模型，CPU smoke）
../.env/bin/python train_pretrain.py --preset tiny --max-steps 200 --device cpu
# 云端 GPU 完整训练
../.env/bin/python train_pretrain.py --preset tiny --device cuda

# 只用于测量长上下文推理速度的短训 checkpoint（Step 17 使用；质量不可用）
../.env/bin/python train_pretrain.py --preset tiny --seq-len 320 --max-steps 40 \
    --checkpoint-dir checkpoints/ctx320 --results-dir results/ctx320 --device cpu

# 第 4 步：从预训练模型做指令微调（SFT）
../.env/bin/python sft_from_base.py --pretrained checkpoints/latest.pt --max-steps 100 --device cpu
# 或从零开始微调（消融实验）
../.env/bin/python sft_from_base.py --from-scratch --max-steps 100 --device cpu
```

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `prepare_corpus.py` | 语料准备：从本地文件或 HuggingFace 下载，按字符数切分 train/val |
| `tokenizer.py` | BPE 分词器训练（纯 stdlib，无第三方依赖），输出 JSON 词表 |
| `model.py` | GPT 模型：RMSNorm + GQA + 门控 SwiGLU + RoPE 位置编码 |
| `train_pretrain.py` | 预训练主脚本：packing + z-loss + loss spike rollback + warmup/cosine LR |
| `sft_from_base.py` | 从预训练 checkpoint 或随机初始化做指令微调 |
| `hf_reference.py` | 可选：HuggingFace Transformers 参考实现对比 |
| `data_sample/` | 预置离线语料样本（gittracked，供 smoke 测试使用） |
| `data/` | 训练语料 + tokenizer 词表（gitignored） |
| `checkpoints/` | 预训练和 SFT 检查点（gitignored） |
| `results/` | 训练记录 JSON（pretrain.json / sft.json，gitignored） |
| `step-12-pretraining.md` | 详细教程文档 |
| `requirements.txt` | Step 12 额外依赖 |

---

## 产出

| 类型 | 路径 | gitignored？ |
|------|------|-------------|
| 训练语料 | `data/train.txt`、`data/val.txt`（由 prepare_corpus.py 生成） | ✅ |
| Tokenizer 词表 | `data/tokenizer.json`（由 tokenizer.py 生成） | ✅ |
| 预训练检查点 | `checkpoints/latest.pt`（每次训练覆盖） | ✅ |
| SFT 检查点 | `checkpoints/latest.pt`（SFT 阶段覆盖） | ✅ |
| 预训练日志 | `results/pretrain.json` | ✅ |
| SFT 日志 | `results/sft.json` | ✅ |

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step12_data.py -q
.env/bin/python -m pytest tests/test_step12_pretrain.py -q
.env/bin/python -m pytest tests/test_step12_sft.py -q
```

---

## 详细教程

📖 [step-12-pretraining.md](step-12-pretraining.md)

---

## 常见问题

**Q1：整个流水线必须按顺序执行吗？**  
是的。`prepare_corpus.py` 产出语料 → `tokenizer.py` 产出词表 → `train_pretrain.py` 产出预训练 checkpoint → `sft_from_base.py` 进行指令微调。每步依赖上一步的文件。

**Q2：为什么建议云端 GPU？**  
预训练阶段模型参数量和训练数据量较大，GPU 可显著加速训练（tiny 模型在 CPU 上 200 步约 90 秒，GPU 可快 10 倍以上）。CPU 仅适合 smoke 验证流程是否正确。

**Q3：`--from-scratch` 和 `--pretrained` 有什么区别？**  
`--pretrained` 从预训练 checkpoint 加载权重做 SFT（推荐）；`--from-scratch` 使用随机初始化的小模型做 SFT 消融，用于对比预训练对下游任务的影响。

**Q4：`data/` 和 `data_sample/` 有什么区别？**  
`data_sample/` 是 gittracked 的预置小语料样本，供无需下载即可运行 smoke 测试；`data/` 是通过 `prepare_corpus.py` 实际生成的训练语料和 tokenizer，不会被提交到 git。

---

## 领域续训（E1）

```bash
cd step12 && python domain_adapt.py --steps 200
```

- **对照**：领域语料续训 vs 通用语料续训（同基座、同步数）；
- **结果（2026-12-14，CPU）**：

| 臂 | 领域 PPL | 通用 PPL |
|---|---|---|
| 基座 | 793.7 | 235.5 |
| 领域臂 | **262.1**（−67%） | 58.8 |
| 通用臂 | 367.9（−54%） | **14.6** |

差异增益 **+13.3pp**（领域臂在领域上更好），判据通过；但基座只训了 200 步，
两类语料都带来大幅提升，所以结论只写成"相对差异"，不能写成"通用能力被保住"。
