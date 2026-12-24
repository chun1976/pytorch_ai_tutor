# torch-ai-tutor 课程完成报告

> 日期：2026-12-22  
> 范围：`step01`–`step29`（28 个可运行章节，`step24` 为知识蒸馏索引）+ `action/` 实战项目 + 研究实验与可验证数据包。  
> 原则：可执行、可验证、可量化；负结果与局限优先保留。

## 1. 结论摘要

- **章节交付**：28 个可运行章节（`step01`–`23`、`25`–`29`），36 项职业能力路线图全部有落地章节或选修承接。
- **测试**：全量 `pytest` **671 passed, 0 skipped**（含 P0-followup 归档数据包重算；ONNX/TensorRT 可选练习已验证）。
- **冒烟**：`make smoke` **24/24 通过，0 fail**（2026-12-22，CPU 约 25 分钟，日志在 `smoke_logs/`）。
- **文档一致性**：`scripts/check_readme.py` 通过（28 个可运行章节，27 张图）；全库 Markdown 相对链接无断链。
- **研究闭环**：
  - E2 蒸馏：v1 否定 → 修正后 v2 **confirmed**（有效教师门槛 + WikiText-103 三方切分 + 3 seeds）；
  - #21 领域蒸馏：**confirmed**（H1/H2）；#21b/#21c/#21d Replay 系列 **partial / not_confirmed / partial**，已收口停止调比例；
  - #22 参数隔离领域适配：**partial**（Benefit 58.3% 通过；Retention 失败；positive interference），完整可验证数据包归档；
  - #23 在线学习：**confirmed**（固定 3 轮门禁/回滚）；E5 多作用域记忆、RQ-02b、RQ-01b、RQ-03 等均有数字结论。
- **保留负结果**：Step 17/19 的负结果、Step 21 本地 rerank inconclusive、Step 22 本地策略 refuted、E2 v1/v2、Replay 未同时过双阈值、#22 Retention 失败、设备逐位可复现不成立等均保留在 `docs/research/RESEARCH_LOG.md`。
- **边界**：TensorRT 练习仅提供 GPU 命令/步骤，不进入 CPU smoke；7B+ 规模只作参考目标，不承诺验收。

## 2. 章节与能力交付

| 轨道 | 章节 | 核心内容 / 已验证能力 |
|---|---|---|
| 基础 | `step01`–`step09` | MLP+MNIST、模块化 Trainer、ViT、图像预处理、归一化/高级优化、PyTorch 核心机制（autograd/Hook/调度器）、DDP、AMP/FSDP/MoE 大规模工程、数据工程（tokenizer/去重/混合） |
| 大模型 | `step10`–`step18` | Scaling Laws 拟合；SFT+LoRA；GPT 预训练（RMSNorm/GQA/SwiGLU/packing/z-loss）；RM+DPO；PPO/GRPO；int8/NF4/GPTQ-lite/QLoRA 量化；统一评估 harness（PPL/BPC/bootstrap/contamination/judge）；KV cache/GQA/paged KV/连续批处理/投机解码/FastAPI；MoE 路由/容量/缩放交叉点 |
| 长上下文与多模态 | `step19`–`step20` | RoPE PI/NTK/YaRN + needle 任务；tiny CLIP + 图像描述（冻结视觉编码器） |
| RAG 与 Agent | `step21`–`step22` | 文档转换/切分/BM25+向量+RRF/引用/拒答/评测/重排；ReAct、三层记忆、记忆→知识、CoT 自洽、Agent-as-Tool、版本门禁、伴随建议 |
| Capstone 与工程 | `step23`、`action/` | 预训练→SFT→量化→评估→服务→扩展报告；运动检测与自动标注实战项目 |
| 工具/记忆/知识/多 Agent | `step25`–`step28` | JSON Schema 工具契约/错误分类/幂等/50 题评测；四层长期记忆与混合检索/冲突/TTL；知识对象版本/校验/在线更新门禁与回滚；两级路由/预算/协作取消/A2A 子集服务 |
| Capstone II 与研究 | `step29` | 四臂消融/回滚；E2 蒸馏复测；#21 领域蒸馏；#21b–d Replay；P0 Pareto 分析；#22 参数隔离 LoRA；完整可验证数据包与校验脚本 |

## 3. 研究实验结论（数字口径）

| 实验 | 关键结果 | 状态 |
|---|---|---|
| E2 v2 蒸馏（WikiText-103 三方切分，3 seeds，T4） | gate ΔCE −0.3345 CI [−0.3387,−0.3301]；test PPL 6.782 vs 7.192，ΔCE −0.0588 CI [−0.0601,−0.0573] | **confirmed** |
| #21 领域蒸馏（IMDb + WikiText，共享 tokenizer） | H1 ΔCE −0.0681 CI [−0.0694,−0.0668]；H2 ΔCE −0.4634 CI [−0.4697,−0.4572]；general 回归 +0.4013 | **confirmed**（H1/H2） |
| #21b Replay 20% | Benefit gap 缩小 62.8%；Retention 保留 36.4% | **partial** |
| #21c Replay 10% | Benefit gap 缩小 42.2%；Retention 保留 74.3% | **not_confirmed** |
| #21d Late-Replay 10% | Benefit gap 缩小 58.8%；Retention 保留 72.9% | **partial** |
| #21 Replay 收口 | 三档均未同时满足 Benefit≥50% + Retention≥80% | **停止该线，不再跑 GPU** |
| P0 已有 checkpoint / dev 曲线 | 39 个 checkpoint 仅最终 step1000；45/45 dev 曲线单调不增；无中间权重 | 未发现已有更优 checkpoint；中间 test Pareto 未验证 |
| #22 参数隔离 LoRA | Benefit 58.3% 通过（general ΔCE −0.2340 CI [−0.2451,−0.2224]）；Retention 失败（domain ΔCE +0.3266 CI [0.3218,0.3314]，ratio −4.80）；Interference_general +0.1673 positive | **partial**（不追加 seeds/调参） |
| #23 在线学习 | Round1 Δ+1.0 CI [1,1] promote；Round2 Δ−0.9 + 12 guard 回归 reject；回滚幂等 | **confirmed** |
| E5 多作用域记忆 | scoped 0.867 vs unscoped 0.467 vs flat 0.067；冲突 2/2 | **confirmed**（合成语料） |
| RQ-02b 真实嵌入检索 | hit@3 0.688 → 1.000，差值 +0.312 CI [0.125,0.562] | **confirmed** |
| RQ-01b 结构化记忆 | 0.70 vs 0.467，差值 +0.233 CI [0.100,0.400] | **confirmed** |
| 设备一致性 | 同权重 fp32 max\|Δlogit\| 3.7e-06、top-1 1.000；fp16 5.9e-03 | **confirmed** |

关键负结果（保留并记录于 `docs/research/RESEARCH_LOG.md`）：E2 v1/v2、Step 19 PI 窗内退化、Step 21 本地学习式 rerank inconclusive、Step 22 本地 π 策略 refuted、Step 17/19 回填负结果、Step 23 同 seed 跨设备逐位可复现不成立（流程可复现成立）。

## 4. 验证证据

| 验证项 | 结果 |
|---|---|
| `pytest -q` | **671 passed, 0 skipped**（2026-12-25；含 P0-followup 归档重算） |
| `make smoke` | **24/24 通过，0 fail**（2026-12-22，CPU 约 25 分钟；日志 `smoke_logs/`） |
| `scripts/check_readme.py` | 通过：28 个可运行章节、27 张图 |
| Markdown 相对链接检查 | 0 断链 |
| #21b/#21c/#21d 数据包校验 | 原始 per-block 数组可重算；`verify_replay.py` 通过 |
| #22 数据包校验 | `verify_domain_adaptation22.py --check-fingerprints` → `ok=true, errors=[]`；P4 verification `ok=true` |
| 设备/云端证据 | T4/DDP/Step23 报告见 `step23/results/`（`t4_smoke/`、`ddp_t4x2/` 等） |
| Step 16 真实 judge | OpenCode Go `deepseek-v4.1-flash` 3 pointwise + 1 pairwise 全 `method=openai`、无 fallback（`step16/results/judge_real_smoke.json`） |
| Step 17 TensorRT（可选） | TensorRT 10.16.1.11/cu12 + T600 fp16：engine 792KB，max|Δlogits| 1.9e-6，GPU 0.136ms vs ORT CPU 24.7ms（`step17/results/tensorrt.json`） |
| P0-followup 中间 checkpoint | T4 单次 807.5s，verdict `not_confirmed`；最终 step1000 两轴最优；复现 max diff 1.05e-5；90 块数组/45 ckpt SHA（`step29/results/p0_intermediate*`） |
| 旧结果只读 | #21b/#21c/#21d/E2 历史结果与阈值未被后续实验修改 |

## 5. 关键产物与导航

- 根入口：`README.md`、`AGENTS.md`、`docs/README.md`
- 课程规划与审计：`docs/plans/curriculum-design.md`、`docs/plans/大模型课程规划.md`、`docs/plans/roadmap-matrix.md`、`docs/plans/ai_grow_path.md`
- 研究：`docs/research/README.md`、`RESEARCH_LOG.md`、`research-protocol.md`，以及 RQ/E/#21/#22 各协议与结果
- #22 完整链路：`docs/research/domain-adaptation-22-preregistration.md`、`-metrics.md`、`-experiment-matrix.md`、`-data-contract.md`、`-implementation-review.md`、`-results.md`
- 可验证数据包：`step29/results/domain_replay*`、`domain_adapt22*`（checkpoints 留在 Kaggle 输出，SHA 在 manifest/provenance）
- 章节教程：每个 `stepNN/README.md` 与 `stepNN/*.md`；快速参考 `docs/guides/step-quick-reference.md`
- 可选部署练习：`step17/export_onnx.py` 与 `docs/...` → 实际在 `step17/step-17-inference.md` 第 8 节（ONNX 全量前向导出 + TensorRT GPU 步骤）

## 6. 局限与边界

1. **CPU/GPU 边界**：本地只做 CPU 数据准备、smoke、推理与测试；训练/调优使用云端 GPU（单卡 T4 / 双卡上限）；7B+ 只作参考。
2. **逐位可复现不成立**：同 seed 跨设备 PPL 存在差异（Step 23 记录），可复现的是流程、数据与指标口径，不是逐位数值。
3. **负结果与已收口局限**：Step 24 为可选索引（实现并入 step29 E2）；Step 16 真实 judge 已用 OpenCode Go 完成 smoke；Step 17 TensorRT 已用 TensorRT 10.16.1.11/cu12 在 T600 完成 tiny GPT fp16 实测（max|Δlogits| 1.9e-6，GPU 0.136ms）；#21 Replay 三档均未双阈值通过（Replay 线已停止，不再跑 GPU）；#22 仅 Benefit 通过、Retention 失败（不追加 seeds/调参）；P0 中间 checkpoint 问题已由新预注册（FROZEN 2026-12-25）+ T4 实验解决：**verdict=`not_confirmed`**（最终 step1000 在 domain/general 两轴均最优，无更优中间 checkpoint；见 `p0-intermediate-checkpoint-results.md`）；同 seed 跨设备逐位复现不成立，流程可复现成立；ONNX/TensorRT 仅可选练习，不进入 CPU smoke/DoD。
4. **行业/部署范围**：TensorRT 需要 NVIDIA 环境，本仓库只提供命令与练习步骤；7B+ 服务化推理不在验收范围。
5. **研究结论适用范围**：#21/#22 结论限于单领域、单预算、冻结数据/教师/种子配置；P0 中间 checkpoint 已验证关闭（`not_confirmed`）；#22 后续机制、Replay 后续策略仍为 closed limitations，不追加 GPU；继续实验必须先写新预注册，不能修改旧阈值或历史结果。
6. **远端 Kaggle 资产**：历史数据集/kernel 保留用于可复现与 checkpoint 追溯（本地旧输出已清理约 1.4GB），未删除远端资产。

## 7. 建议后续

- 学习者：按 `README.md` 的章节轨道学习，逐章运行对应命令与测试；用 `make smoke` 做最终验收。
- 研究/工程延伸：如需继续 #21/#22 方向，先新预注册（双教师、改变 Retention 参照、KV cache 感知 ONNX 导出等），保持负结果与阈值冻结。
- 部署方向：在 NVIDIA 环境按 `step17/step-17-inference.md` §8 完成 ONNX → TensorRT 练习并记录精度/延迟；不要把练习产物当作验收结果。
