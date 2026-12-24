# torch-ai-tutor 待办计划

## Phase 1：已完成 ✅

- [x] Step 01-09 代码修复与统一
- [x] 冗余文件清理
- [x] 数据工程脚本创建（tokenizer/dedup/mixture/preprocess）
- [x] DDP 分布式训练实现（Step 07）
- [x] PyTorch 核心机制补充（Step 06）

## Phase 2：已完成 ✅

- [x] Step 01 MLP 教程合并（mlp_tutorial.py）
- [x] Step 05 文档合并（4→1）
- [x] action/transformer.py 重命名为 dataset_split.py
- [x] README.md 更新对齐实际结构

## Phase 3：大模型课程地基（Step 10/11）

> 详细施工图见 [大模型课程规划](大模型课程规划.md)。

### Step 10：Scaling Laws

- [x] 实验运行器 `scaling_laws.py` + 可缩放 ViT `model.py`
- [x] 教程文档 `step-10-scaling-laws.md`
- [x] 回归测试 `tests/test_step10_scaling.py`
- [x] 新增语言模型版实验 `scaling_laws_lm.py`（交叉熵 loss）
- [x] 新增幂律拟合 `fit_scaling_law.py`（`L(N,D)` + compute-optimal 外推）
- [x] 重跑 `--config default --epochs 5` 并提交 `results/` 与 `results/plots/`
- [x] 文档明确 MNIST 版为「视觉代理实验」
- [x] 修复 `generate_plots` 的 `np.polyfit` 维度 bug（改用 `lstsq`）
- [x] 修复 `DecoderOnlyLM.forward` 的 teacher-forcing 形状 bug（`logits[:, :-1]`）

### Step 11：SFT + LoRA

- [x] Decoder-only LM + LoRA 实现（`model.py`）
- [x] 训练脚本 `sft_lora.py` + 教学版 `sft_lora-explain.py`
- [x] 教程文档 `step-11-sft-lora.md`
- [x] 回归测试 `tests/test_step11_sft.py`
- [x] 数据可复现：`prepare_data.py` + `seed_data/`（当前 `data/` 被 gitignore）
- [x] 依赖声明 `requirements.txt`
- [x] 词表对齐（去掉固定 5025 的浪费）
- [x] dropout 语义拆分（模型 / LoRA 分支）
- [x] 真正的门控 SwiGLU（当前名实不符）
- [x] 修复 `merge_and_unload` 的 bias 形状 bug
- [x] 文档参数量与预期输出改为实测值
- [x] 数据扩充到 389 条（含 6 类任务）
- [x] 新增 `tests/test_step11_prepare_data.py`（12 项）
- [x] 新增 `export.py`（LoRA 折叠导出）+ 6 项测试
- [x] 修复 LoRA 与 RoPE 的顺序（LoRA 先叠加再旋转），使推理可折叠
- [x] 新增 `evaluate.py`（PPL + LoRA/全参对比）+ 6 项测试
- [x] `sft_lora-explain.py` Trainer 逻辑同步（冻结 / checkpoint_dir / device auto）

## Phase 4：大模型课程（Step 12–24）

- [x] Step 12：预训练（tiny GPT + packing + z-loss + 续训）
- [x] Step 13：奖励模型（Bradley-Terry）+ DPO
- [x] Step 14：PPO / GRPO
- [x] Step 15：量化（PTQ / QAT / GPTQ-lite / NF4）
- [x] Step 16：评估体系（adapters / datasets / metrics / 生成式 judge / 污染检测 / report）
- [x] Step 17：推理与服务（KV cache / GQA / batching / FastAPI；可选 ONNX/TensorRT；Mini PC / Mac Studio / DGX Spark 部署）
- [x] Step 18：MoE（路由 + 负载均衡）
- [x] Step 19：长上下文（RoPE 插值 / NTK / YaRN）
- [x] Step 20：多模态（tiny CLIP + 投影层）
- [x] Step 21：RAG 工程化（文档转 MD / 标签化 / 切分 / 向量化 / 混合召回 / 引用 / 评测）
- [x] Step 22：Agent 工程化（从 0 / 基于 π / 嵌套 / 记忆管理 / 持续开发 / 伴生共生 / 知识·CoT / 哲学逻辑·元认知）
- [x] Step 23：Capstone（端到端 pipeline + 报告）
- [x] Step 24（可选）：知识蒸馏（仅索引，内容并入 step29）

## Phase 5：质量保障

- [x] 每个 step 的 Python 文件通过 `py_compile` 验证（213 个文件全过，2026-12-17；修复 `step02/train-explain.py` 语法错误）
- [x] Step 01-04 确保能跑通 1 epoch（Step01–03 smoke + Step04 `data_augmentation.py --epochs 1`：1 轮 Test Acc 95.32%，2026-12-18）
- [x] Step 07 DDP 确保 `torchrun` 可执行（T4×2 已验证，2026-12-16）
- [x] 所有 `.md` 教程检查链接与引用（2026-12-17；Step 01 补齐、Step 02/07 对齐代码）
- [x] 统一命名规范（kebab-case）：审计完成；Step08 `train_amp.py`/`train_fsdp.py`/`train_deepspeed.py` 修正为 snake_case；Python 代码 snake_case / 教程文档 kebab-case，历史 `.py-explain.py` 后缀与旧教程名保留（AGENTS.md）
- [x] `pytest` 全量通过（**671 passed, 0 skipped**，CPU，2026-12-25；含 P0-followup 归档数据包重算）

## 文档完善

- [x] 每个 step 添加快速参考卡片（汇总页 `docs/guides/step-quick-reference.md`，覆盖 28 个可运行章节）
- [x] 完善 `ai_grow_path.md` 的工程化项目推荐（6 个项目 brief，绑定现有 Step 与验收）
- [x] 添加常见问题 FAQ（`docs/guides/faq.md`，README/docs 导航已链接）
- [x] 维护 [大模型课程规划](大模型课程规划.md) 的进度看板（Step10–29 + E2 v2/E5/50 题同步，2026-12-18）
- [x] 最终验收与课程收尾（2026-12-22）：`make smoke` 24/24 通过（CPU 约 25 分钟）；全量 pytest 662 passed, 0 skipped；可选 ONNX/TensorRT 练习（`step17/export_onnx.py` + 教程 §8）；本地清理旧 Kaggle 输出/暂存 ~1.4GB；最终报告 `docs/guides/course-completion-report.md`
- [x] 收尾项确认（2026-12-23）：Step 16 真实 judge smoke（OpenCode Go `deepseek-v4.1-flash`，3 pointwise + 1 pairwise）；Step 24 保持索引并清理 README；全局 DoD 改模板说明；远端 Kaggle 资产保留可复现；TensorRT 无运行时，仅文档练习；研究未决项作为 closed limitations 收口
- [x] P0 中间 checkpoint Test Pareto 新预注册（2026-12-25 FROZEN：`docs/research/p0-intermediate-checkpoint-preregistration.md`；未实现/未跑 GPU）
- [x] P0-followup 实现与 CPU 测试审查（2026-12-25：`domain_replay_p0.py`/`verify_p0_intermediate.py`/kernel/9 tests，8 pass+1 skip；见 `docs/research/p0-intermediate-checkpoint-implementation-review.md`；未跑 GPU）
- [x] P0-followup GPU 授权与单次 T4 运行（2026-12-25：kernel v1 commit `c60b42e`，807.5s；三档教师/基线/数据 SHA 匹配；最终点复现通过；verdict **not_confirmed**；结果归档 `step29/results/p0_intermediate*`；见 `docs/research/p0-intermediate-checkpoint-results.md`）
- [x] TensorRT 环境与 tiny GPT 实测（2026-12-24）：独立 venv `~/.venvs/tensorrt`，tensorrt-cu12 10.16.1.11；fp16 engine max|Δlogits| 1.9e-6，GPU 0.136ms vs ORT CPU 24.7ms；见 `step17/results/tensorrt.json`

## 复测记录

- [x] **E2 蒸馏复测 v2**（2026-12-18，T4）：WikiText-103 三方切分 + 有效教师门槛 + 3 seeds；gate ΔCE −0.3345 CI [−0.3387,−0.3301]；test PPL 6.782 vs 7.192，ΔCE −0.0588 CI [−0.0601,−0.0573] → **confirmed**；原/v1 负结果留档（`docs/research/E2-retest-2.md`）。

## 路线图补齐

- [x] **#23 在线学习**（2026-12-19，`step27/online_update.py`，CPU）：有界反馈诱导候选 → CI+零回归门禁 → promote/reject → 幂等 rollback/事件重放；verdict confirmed（合成任务，非权重更新）。证据：`step27/results/online.json`、`docs/research/online-learning.md`。
- [x] **#21 领域蒸馏**（2026-12-20，T4，`step29/domain_distill.py`）：IMDb 领域 + 共享 tokenizer + 有效教师门槛；H1 ΔCE −0.0681 CI [−0.0694, −0.0668]，H2 ΔCE −0.4634 CI [−0.4697, −0.4572] → confirmed；通用 test 回归 +0.4013 留档。
- [x] **#21b Replay 混合领域蒸馏**（2026-12-20，T4，`step29/domain_replay.py`）：80/20 replay；benefit 通用回归 gap 缩小 62.8%（ΔCE −0.2522 CI [−0.2624,−0.2418]），retention 仅保留 36.4% H1（ΔCE −0.0248），顶层 **partial**；完整可验证数据包（blocks.npz/manifest/verify）已归档。
- [x] **#21c Replay 10%**（2026-12-21，T4，`step29/domain_replay10.py`）：90/10 replay；benefit gap 缩小 42.2%（<50%，ΔCE −0.1695 CI [−0.1774,−0.1618]），retention 保留 74.3%（<80%，ΔCE −0.0506），顶层 **not_confirmed**；完整可验证数据包（blocks.npz/manifest/verify）已归档。
- [x] **#21d Late-Replay**（2026-12-21，T4，`step29/domain_replay_late.py`）：前 500 步 domain、后 500 步 20% replay（总 10%）；benefit gap 缩小 58.8%（ΔCE −0.2362 CI [−0.2450,−0.2273]），retention 保留 72.9%（<80%，ΔCE −0.0496），顶层 **partial**；完整可验证数据包已归档。
- [x] **#21 Replay 系列收口**（2026-12-21）：三档（uniform20 / uniform10 / late10）均未同时满足 benefit≥50% + retention≥80%，停止该线、不再跑 GPU；trade-off 总结归档 `docs/research/domain-replay-tradeoff.md`。
- [x] **P0 已有 checkpoint/曲线 Pareto 分析**（2026-12-21）：39 个 checkpoint 均只保存最终 step1000；45/45 条 dev 曲线单调不增；无中间权重，无法重评中间 test Pareto；未发现已有更优 checkpoint；见 `docs/research/domain-pareto-analysis.md`。

## #22 参数隔离领域适配（协议 FROZEN + Gate 3/4 完成，结果 partial）

- [x] 四份协议澄清稿：`domain-adaptation-22-preregistration.md`、`-metrics.md`、`-experiment-matrix.md`、`-data-contract.md`（2026-12-21；未实现、未跑 GPU）
- [x] 协议冻结确认（2026-12-21：四份文档 FROZEN 并提交）
- [x] 核心 LoRA 实现与 CPU 测试（`domain_adapt22.py`/`verify_domain_adaptation22.py`/`domain_adapt22_kernel.py`/9 tests；CPU smoke 通过；见 `docs/research/domain-adaptation-22-implementation-review.md`）
- [x] Gate 3 补全与复审（2026-12-21：P1/P2/P3 编排、P2 r2/a4 与 r8/a16 诊断、诊断不产出最终 verdict、kernel `import os`、结果契约字段、三 seed gate 复用、verifier 严格冻结 SHA、真实 base/teacher checkpoint SHA 验证；见 `docs/research/domain-adaptation-22-implementation-review.md`）
- [x] GPU 实验授权与 T4 运行（2026-12-21：kernel version 2，commit `703e048`；P1→P2→P3→P4 完成；result **partial**：Benefit 58.3% 通过、Retention 失败、positive interference；P4 verify ok=true；见 `docs/research/domain-adaptation-22-results.md`）
- [x] 结果归档与文档同步（2026-12-21：`step29/results/domain_adapt22*` 完整包；9 项 #22 测试全部通过；全量 661 passed, 0 skipped；不追加 seeds/调参，后续需新预注册）
