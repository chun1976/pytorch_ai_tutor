# PyTorch AI 教程项目 (torch-ai-tutor)

一个完整的 PyTorch 深度学习教程项目，从零基础到高级 AI 工程师的系统性学习路径。

## 📚 项目简介

本项目提供**可执行、可验证、可量化**的 AI 学习路径，通过 23 个可运行章节 + 36 步能力路线图（含 Agent 与知识工程专题），帮助学习者逐步掌握 PyTorch 与大模型工程。

### 核心特点

- **渐进式学习**：从 MLP 到 Vision Transformer，每步独立完整
- **工程化实践**：理论 + 可运行代码 + 训练框架
- **实战导向**：包含运动检测等真实应用场景
- **完整路线图**：36 步任务分解，并与仓库章节双向对应（含 step25–29）

### 🎯 学习路径概览

| 阶段 | 周期 | 内容 |
|------|------|------|
| 初级 → 中级 | 6-12 个月 | Step 01-09：MLP → ViT → 分布式训练 → 数据工程 |
| 中级 → 高级 | 12-24 个月 | Transformer 深入、大模型训练（SFT/RLHF）、Diffusion、多模态 |
| Agent 与知识工程 | 3-6 个月 | 工具协议、长期记忆、知识对象、多 Agent 与累积改进（Step 25–29） |
| 高级科学家 | 2-5 年 | 架构创新、理论融合、大规模系统 |

> 完整路线图和 36 步详细任务分解详见 [完整成长路径](docs/plans/ai_grow_path.md)

### 📁 项目结构

```
torch-ai-tutor/
├── step01/                 MLP + MNIST 完整训练流程
├── step02/                 模块化、可复用训练框架
├── step03/                 从零构建 Vision Transformer
├── step04/                 torchvision.transforms 图像预处理
├── step05/                 归一化原理 + Transformer 高级优化
├── step06/                 PyTorch 核心机制（autograd/Hook/调度器）
├── step07/                 分布式数据并行训练（DDP）
├── step08/                 大规模训练（AMP/ZeRO/FSDP）
├── step09/                 数据工程（tokenizer/去重/混合/预处理）
├── step10/                 缩放定律（Scaling Laws）实验
├── step11/                 指令微调（SFT）+ LoRA 低秩适配
├── step12/                 预训练（GPT：RMSNorm/GQA/SwiGLU + packing）
├── step13/                 对齐（奖励模型 + DPO）
├── step14/                 强化学习对齐（PPO + GRPO）
├── step15/                 量化（PTQ / QAT / GPTQ-lite / NF4 + QLoRA）
├── step16/                 评估体系（统一 PPL/BPC、judge、污染检测、报告）
├── step17/                 推理与服务（KV cache / GQA / paged KV / 连续批处理 / 投机解码 + FastAPI）
├── step18/                 MoE（top-k 路由 / capacity / 负载均衡 / dense 对照）
├── step19/                 长上下文（RoPE PI / NTK / YaRN + needle 测试）
├── step20/                 多模态（tiny CLIP + 投影层 + 图像描述）
├── step21/                 RAG（转换 / 切分 / BM25+dense / 引用 / 拒答 / 评测）
├── step22/                 Agent（ReAct / 三层记忆 / 记忆→知识 / 组合 / 版本门禁）
├── step23/                 Capstone（预训练→SFT→量化→评估→服务→扩展 + 报告）
├── step24/                 知识蒸馏（可选，仅索引）
├── step25/                 工具协议（JSON Schema / 错误分类 / 幂等 / 20 任务评测）
├── step26/                 长期记忆（四层 + 索引与日志 + 冲突/遗忘 + RQ-02）
├── step27/                 知识对象（思维链 → 版本化可调用单元，类 DLL 语义）
├── experiments/            跨章节实验（GPU 回填套件、记忆存储基准）
├── mathviz/                数学可视化生成器（13 张图 → docs/figures）
├── action/                 实战项目：运动检测与数据标注
├── docs/                    📖 路线图、课程规划、研究协议、数学可视化、厂商基线
└── README.md               本文件
```

## 🚀 快速开始

### 环境要求

- Python 3.12
- PyTorch 2.x
- **训练/调优需要云端 CUDA GPU（最低 8GB 显存）**；本地 CPU 仅用于数据准备、smoke、推理
- 云端环境与实例选择见 [云端 GPU 运行指南](docs/guides/cloud-gpu-guide.md)

### 安装

```bash
pip install torch torchvision tensorboard
pip install ultralytics opencv-python Pillow
```

### 运行示例

> 下列命令用 CPU smoke 验证流程；正式训练请改用云端 GPU（≥8GB）并把 `--device cpu` 换成 `--device cuda`。

```bash
# Step 1: MLP 训练
cd step01 && python mlp_tutorial.py --epochs 15 --lr 1e-3

# Step 2: 模块化训练框架
cd step02 && python train.py --batch-size 128 --epochs 10 --lr 0.001

# Step 3: Vision Transformer
cd step03 && python train_transformer.py

# Step 7: DDP 分布式训练
torchrun --standalone --nproc_per_node=2 step07/train.py

# Step 9: 数据工程
cd step09 && python tokenizer_train.py --vocab-size 5000

# Step 10: Scaling Laws（快速验证）
cd step10 && python scaling_laws.py --config minimal --epochs 3

# Step 11: 指令微调 + LoRA
cd step11 && python prepare_data.py --expand 330
cd step11 && python sft_lora.py --epochs 20 --batch-size 4 --lora-rank 4

# Step 12: 预训练（tiny GPT）
cd step12 && python prepare_corpus.py --chars 200000
cd step12 && python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json
cd step12 && python train_pretrain.py --preset tiny --max-steps 200 --device cpu
cd step12 && python sft_from_base.py --max-steps 100 --device cpu

# Step 13: 奖励模型 + DPO
cd step13 && python make_preference_data.py
cd step13 && python train_rm.py --epochs 3 --device cpu
cd step13 && python dpo_train.py --sft-checkpoint ../step11/checkpoints/latest.pt --max-steps 120 --device cpu

# Step 14: PPO / GRPO
cd step14 && python ppo_train.py --steps 40 --device cpu
cd step14 && python grpo_train.py --steps 20 --device cpu

# Step 15: 量化对比
cd step15 && python benchmark.py --device cpu
cd step15 && python qlora_nf4.py --steps 20 --device cpu

# Step 16: 统一评估
cd step16 && python eval_harness.py --config configs/default.yaml

# Step 17: 推理与服务（KV cache / 连续批处理 / 投机解码 / FastAPI）
cd step17 && python kv_cache.py --seq-lens 64 96
cd step17 && python bench.py --concurrency 1 2 4

# Step 18: MoE vs dense（同激活参数对比）
cd step18 && python train_compare.py

# Step 19: RoPE 长上下文扩展（课程微调 + 四种 RoPE 对比）
cd step19 && python compare_rope.py --target-len 2048

# Step 20: 多模态（CLIP 检索 + 图像描述）
cd step20 && python train_clip.py && python train_caption.py

# Step 21: RAG 全链路（转换→切分→索引→检索→回答→评测）
cd step21 && python prepare_docs.py --input ../docs ../step17 --out data/docs_md

# Step 22: Agent（离线评测 + 可选 LLM policy）
cd step22 && python agent_eval.py

# Step 23: Capstone 全链路（tiny，CPU ~35s）
cd step23 && python pipeline.py

# Step 25: 工具协议（20 任务，含无校验对照）
cd step25 && python eval_tools.py && python eval_tools.py --no-validate --out results/tools_no_schema.json

# Step 26: 长期记忆检索评测（词法 vs 向量 vs 混合）
cd step26 && python eval_retrieval.py

# Step 27: 知识对象（版本解析 + 调用）
cd step27 && python -m pytest ../tests/test_step27_registry.py -q
```

### 运行测试

```bash
# 使用项目虚拟环境（Python 3.12）
.env/bin/python -m pytest -q

# 只跑某一步
.env/bin/python -m pytest tests/test_step11_sft.py -q
```

## 📖 文档导航

| 文档 | 说明 |
|------|------|
| [完整成长路径](docs/plans/ai_grow_path.md) | 36 步详细路线图、三级任务分解、工程化项目推荐 |
| [大模型课程规划](docs/plans/大模型课程规划.md) | Step 10–24 施工图：预训练 → 对齐 → 量化 → 推理 → 评估 |
| [云端 GPU 运行指南](docs/guides/cloud-gpu-guide.md) | 训练/调优的云端环境、实例、显存与同步约定 |
| [研究协议](docs/research/research-protocol.md) | RQ 预注册、判据、停止条件；允许 inconclusive |
| [研究日志](docs/research/RESEARCH_LOG.md) | 负结果优先的结论登记 |
| [Step 25–29 规划](docs/plans/steps-25-29-plan.md) | 记忆与累积改进段的规格与验收 |
| [边界规划](docs/plans/boundaries-25-29.md) | 接口/数据/评测/资源/失败边界 |
| [知识对象规范](docs/agent/knowledge-object-spec.md) | 六个特征与逐条验收状态 |
| [记忆存储基准](docs/agent/memory-storage.md) | 文件 vs 索引 vs 日志的 20k 条实测 |
| [数学可视化](docs/guides/math-visualizations.md) | 27 张图的索引：原理 → 几何 → 应用 → 边界 |
| [数学知识图谱](docs/math/README.md) | 每主题：原理 → 推导 → 几何 → 代码锚点 → 教材来源 |
| [厂商事实基线](docs/agent/labs/README.md) | Anthropic / OpenAI / Google 的记忆与 Agent 语义（带日期）|
| [多硬件部署指南](docs/guides/deployment-hardware.md) | Mini PC / Mac Studio / DGX Spark 上的 LLM + Agent 记忆体部署 |
| [知识补充：哲学/逻辑/元认知](docs/guides/knowledge-foundations.md) | Agent 知识体系的理论底座与练习 |
| [PyTorch 数据结构与算法](docs/guides/ai训练相关的数据结构和算法.md) | Tensor、Autograd、nn.Module、优化器等核心技术参考 |
| 各 step 目录下的 `.md` 文件 | 每个步骤的详细教程文档 |

## 🔧 技术栈

PyTorch · torchvision · OpenCV · YOLO · TensorBoard

## 🤝 贡献

欢迎提交 Issue 和 Pull Request。

## 📄 许可证

本项目仅供学习使用。
