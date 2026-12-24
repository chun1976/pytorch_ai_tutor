# PyTorch AI 教程项目 (torch-ai-tutor)

一个完整的 PyTorch 深度学习教程项目，从零基础到高级 AI 工程师的系统性学习路径。

## 📚 项目简介

本项目提供**可执行、可验证、可量化**的 AI 学习路径，通过 28 个可运行章节（step01–23、25–29；step24 为索引）+ 36 项能力路线图（不是 36 个章节），帮助学习者逐步掌握 PyTorch 与大模型工程。

### 核心特点

- **渐进式学习**：从 MLP 到 Vision Transformer，每步独立完整
- **工程化实践**：理论 + 可运行代码 + 训练框架
- **实战导向**：包含运动检测等真实应用场景
- **完整路线图**：36 项职业能力分解（与仓库 `stepNN` 编号不同），附章节映射与决策矩阵

### 🎯 学习路径概览

| 轨道 | 章节 | 建议周期 | 内容 |
|------|------|---------|------|
| 基础 | `step01`–`step09` | 6–12 个月 | MLP → ViT → DDP → 数据工程 |
| 大模型 | `step10`–`step23` | 6–12 个月 | 缩放律 → 预训练 → 对齐 → 量化 → 评估 → 服务 → Capstone |
| Agent 与知识 | `step25`–`step29` | 3–6 个月（可与上一行并行） | 工具协议 → 记忆 → 知识对象 → 多 Agent → Capstone II |
| 研究与系统 | 路线图后半段（不含章节号） | 2–5 年 | 理论融合、架构创新、大规模系统 |

> **两种编号不是一回事**：`stepNN/` 是可运行章节；路线图的 Step 01–36 是职业能力分解。
> 映射表见 [完整成长路径](docs/plans/ai_grow_path.md) 末尾。
> `step24` 为知识蒸馏索引（内容并入 `step29`）。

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
├── step25/                 工具协议（JSON Schema / 错误分类 / 幂等 / 50 任务评测）
├── step26/                 长期记忆（四层 + 索引与日志 + 冲突/遗忘 + RQ-02 / E5 多作用域）
├── step27/                 知识对象（版本化可调用单元 + 在线更新门禁/回滚）
├── step28/                 多 Agent 路由（A2A 子集 / 预算 / 协作取消）
├── step29/                 Capstone II（四臂消融 / 回滚 / E2 蒸馏 / #21 领域蒸馏 / #21b–d Replay）
├── experiments/            跨章节实验（GPU 回填、存储基准、设备一致性）
├── mathviz/                数学可视化生成器（27 张图 → docs/figures）
├── scripts/                冒烟与 README 一致性检查（smoke.sh / check_readme.py）
├── Makefile                make smoke / make test
├── tests/                  全库测试（pytest，28 章共用）
├── action/                 实战项目：运动检测与数据标注
├── docs/                    📖 路线图、课程设计、研究协议、数学图谱、厂商基线
└── README.md               本文件
```

## 🚀 快速开始

### 环境要求

- Python 3.12
- PyTorch 2.x
- **训练/调优需要云端 CUDA GPU（最低 8GB 显存）**；本地 CPU 仅用于数据准备、smoke、推理
- 课程验收环境为**单卡 T4 + 双卡上限**；更多卡与 7B+ 规模只作参考目标，不承诺验收
- 云端环境与实例选择见 [云端 GPU 运行指南](docs/guides/cloud-gpu-guide.md)

### 安装

```bash
python3.12 -m venv .env            # 仓库测试默认使用 .env/bin/python
source .env/bin/activate
pip install torch torchvision tensorboard numpy matplotlib
pip install pyyaml jsonschema fastapi uvicorn httpx pytest
# 仅实战项目（action/）需要：
pip install ultralytics opencv-python Pillow
```

### 运行示例

> 下列命令用 CPU smoke 验证流程；正式训练请改用云端 GPU（≥8GB）并把 `--device cpu` 换成 `--device cuda`。
> 想一次性验证这些命令：`make smoke`（逐条执行 README 命令，日志在 `smoke_logs/`）；
> 只跑一章：`ONLY=step25 make smoke`。
> 最近一次全量：**2026-12-22，24/24 通过，CPU 约 25 分钟**（日志在 `smoke_logs/`）。

```bash
# 所有命令都从仓库根目录执行；括号内切换到对应章节
# 下列命令为 CPU smoke；正式训练请换 --device cuda（云端 GPU ≥8GB）

# Step 1: MLP
(cd step01 && python mlp_tutorial.py --epochs 15 --lr 1e-3)

# Step 2: 模块化训练框架
(cd step02 && python train.py --batch-size 128 --epochs 10 --lr 0.001)

# Step 3: Vision Transformer
(cd step03 && python train_transformer.py --epochs 1)

# Step 7: DDP（必须用 train_ddp.py）
(cd step07 && torchrun --standalone --nproc_per_node=2 train_ddp.py --epochs 1)

# Step 9: 数据工程
(cd step09 && python tokenizer_train.py --vocab-size 5000)

# Step 10: Scaling Laws（快速验证）
(cd step10 && python scaling_laws.py --config minimal --epochs 3 --device cpu)

# Step 11: 指令微调 + LoRA
(cd step11 && python prepare_data.py --expand 330 \
  && python sft_lora.py --epochs 1 --batch-size 4 --lora-rank 4)

# Step 12: 预训练（tiny GPT）+ SFT（CPU smoke）
(cd step12 && python prepare_corpus.py --chars 200000 \
  && python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json \
  && python train_pretrain.py --preset tiny --max-steps 200 --device cpu \
  && python sft_from_base.py --max-steps 100 --device cpu)

# Step 13: 奖励模型 + DPO
# 注意：不要传 step11/step12 的检查点——它们与 step13 的模型架构不同
(cd step13 && python make_preference_data.py \
  && python train_rm.py --epochs 1 --device cpu \
  && python dpo_train.py --max-steps 40 --device cpu)

# Step 14: PPO / GRPO（读取 step13 生成的偏好数据）
(cd step14 && python ppo_train.py --steps 10 --device cpu \
  && python grpo_train.py --steps 10 --device cpu)

# Step 15: 量化对比
(cd step15 && python benchmark.py --device cpu && python qlora_nf4.py --steps 20 --device cpu)

# Step 16: 统一评估
(cd step16 && python eval_harness.py --config configs/default.yaml)

# Step 17: 推理与服务（自带 uvicorn 探针）
(cd step17 && python kv_cache.py --seq-lens 64 96 && python bench.py --concurrency 1 2 4)

# Step 18: MoE vs dense
(cd step18 && python train_compare.py --steps 40 --eval-batches 2)

# Step 19: RoPE 长上下文（需要 step12 的检查点）
(cd step19 && python compare_rope.py --checkpoint ../step12/checkpoints/latest.pt --target-len 1024 --n-per-depth 5)

# Step 20: 多模态
(cd step20 && python train_clip.py --steps 100 && python train_caption.py --steps 50)

# Step 21: RAG 全链路
(cd step21 && python prepare_docs.py --input ../docs ../step17 --out data/docs_md)

# Step 22: Agent
(cd step22 && python agent_eval.py)

# Step 23: Capstone（前置：step12/data/tokenizer.json 与 step11/data/alpaca_style.jsonl）
(cd step23 && python pipeline.py)

# Step 25: 工具协议（含无校验对照）
(cd step25 && python eval_tools.py && python eval_tools.py --no-validate --out results/tools_no_schema.json)

# Step 26: 长期记忆检索评测（词法 vs 向量 vs 混合）
(cd step26 && python eval_retrieval.py && python eval_multiscope.py)

# Step 27: 知识对象（版本解析）
(cd step27 && python -c "from registry import Registry; print(Registry('objects').resolve('add_2_3').version)")

# Step 28: 多 Agent 路由（单 Agent vs 路由）
(cd step28 && python eval_multi.py)

# Step 29: Capstone II（40 题四臂消融 + 回滚）
(cd step29 && python capstone2_pipeline.py --config configs/tiny.yaml --skip-train)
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
| [完整成长路径](docs/plans/ai_grow_path.md) | 36 步能力路线图（含与仓库章节的映射） |
| [路线图审计](docs/plans/roadmap-audit.md) | 2026-12 校准：替换不可测条目及理由 |
| [Step 28/29 详细规格](docs/plans/steps-28-29-spec.md) | 协议/文件/指标/验收/失败边界/预算 |
| [课程设计](docs/plans/curriculum-design.md) | 理论地图 M1–M10 → 章节 → 实验（含待设计规格） |
| [36 步决策矩阵](docs/plans/roadmap-matrix.md) | 章节/并入/选修/不设章节，及仅需补的两项规划 |
| [大模型课程规划](docs/plans/大模型课程规划.md) | Step 10–29 施工图：预训练 → 对齐 → 量化 → 推理 → 评估 → Agent |
| [云端 GPU 运行指南](docs/guides/cloud-gpu-guide.md) | 训练/调优的云端环境、实例、显存与同步约定 |
| [章节快速参考](docs/guides/step-quick-reference.md) | 28 个可运行章节的命令 / 核心概念 / 产物速查 |
| [课程完成报告](docs/guides/course-completion-report.md) | 最终验收（670 passed / 1 skipped；smoke 24/24）、章节与研究结论、局限与产物索引 |
| [常见问题 FAQ](docs/guides/faq.md) | 环境、CPU/GPU、数据下载、smoke、复现与术语常见坑 |
| [研究协议](docs/research/research-protocol.md) | RQ 预注册、判据、停止条件；允许 inconclusive |
| [研究文档总览](docs/research/README.md) | 全部实验协议/结果/负结果索引 |
| [#22 参数隔离领域适配协议](docs/research/domain-adaptation-22-preregistration.md) | 协议 FROZEN；Gate 3 通过；T4 结果 **partial** |
| [#22 实现审查](docs/research/domain-adaptation-22-implementation-review.md) | Gate 3/4 记录：P1–P4、严格校验、真实 checkpoint SHA 验证 |
| [#22 实验结果](docs/research/domain-adaptation-22-results.md) | T4 partial：Benefit 58.3% 通过；Retention 失败；positive interference |
| [研究日志](docs/research/RESEARCH_LOG.md) | 负结果优先的结论登记 |
| [RQ 预注册](docs/research/RQ-01.md) | RQ-01 / 01b / 02 / 02b / 03 / 03b 的判据与结果 |
| [Replay 系列收口](docs/research/domain-replay-tradeoff.md) | #21b/#21c/#21d 三档 Replay 的 trade-off 总结与停止决定 |
| [P0 Checkpoint Pareto 分析](docs/research/domain-pareto-analysis.md) | 已有 checkpoint/dev 曲线是否隐藏更优 Pareto 点 |
| [设备一致性](docs/research/device-parity.md) | 同权重 CPU/GPU 数值差（fp32 3.7e-06） |
| [Step 25–29 规划](docs/plans/steps-25-29-plan.md) | 记忆与累积改进段的规格与验收 |
| [边界规划](docs/plans/boundaries-25-29.md) | 接口/数据/评测/资源/失败边界 |
| [知识对象规范](docs/agent/knowledge-object-spec.md) | 六个特征与逐条验收状态 |
| [记忆存储基准](docs/agent/memory-storage.md) | 文件 vs 索引 vs 日志的 20k 条实测 |
| [数学可视化](docs/guides/math-visualizations.md) | 27 张图的索引：原理 → 几何 → 应用 → 边界 |
| [数学知识图谱](docs/math/README.md) | 每主题：原理 → 推导 → 几何 → 代码锚点 → 教材来源 |
| [厂商事实基线](docs/agent/labs/README.md) | Anthropic / OpenAI / Google 的记忆与 Agent 语义（带日期）|
| [安全基线](docs/guides/security-baseline.md) | 密钥与数据属于基础设施；模型侧只有三类问题面 |
| [边缘部署（选修）](docs/guides/edge-deploy.md) | 为什么不设章节；可接的已有材料 |
| [MLOps（选修）](docs/guides/mlops.md) | 课程已有机制与 MLOps 概念的对照 |
| [多硬件部署指南](docs/guides/deployment-hardware.md) | Mini PC / Mac Studio / DGX Spark 上的 LLM + Agent 记忆体部署 |
| [知识补充：哲学/逻辑/元认知](docs/guides/knowledge-foundations.md) | Agent 知识体系的理论底座与练习 |
| [PyTorch 数据结构与算法](docs/guides/ai训练相关的数据结构和算法.md) | Tensor、Autograd、nn.Module、优化器等核心技术参考 |
| 各 step 目录下的 `.md` 文件 | 每个步骤的详细教程文档 |

## 🔧 技术栈

PyTorch · torchvision · NumPy/Matplotlib · FastAPI/uvicorn · jsonschema · TensorBoard · OpenCV/YOLO（实战项目）

## 🤝 贡献

欢迎提交 Issue 和 Pull Request。

## 📄 许可证

本项目仅供学习使用。
