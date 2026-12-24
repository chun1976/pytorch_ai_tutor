# 研究日志（负结果优先）

格式：RQ → 结果 → 状态。只记有数字的结论；推测不记。

| 日期 | 主题 | 结果（数字） | 状态 |
|---|---|---|---|
| 2026-12 | Step 19：PI 位置插值在窗内 | 2k/4k 检索率低于 raw，最多 −25pp | refuted（在该设定下） |
| 2026-12 | Step 21：本地学习式 rerank | recall@5 +0.3pp，CI 跨 0 | inconclusive |
| 2026-12 | Step 21：预训练 rerank API | +4.33pp recall@5，CI [1.0, 8.0] | confirmed |
| 2026-12 | Step 22：本地 π 策略 | 无法完成多步工具任务 | refuted |
| 2026-12 | Step 23：同 seed 跨设备 PPL | CPU 48.8 vs T4 56.0，同配置同 seed | 结论：逐位可复现不成立，流程可复现成立 |
| 2026-12 | Step 26：离线 hash embedder 的语义能力 | `dark mode` vs `night theme` 相似度 < 0.3 | refuted（词法替代品不具语义） |
| 2026-12 | Step 25：无 schema 校验对照（20 题） | 完成率 1.00 → 0.95，1 个 internal 错误 | confirmed（校验有价值，效应小） |
| 2026-12-17 | Step 25：E3 扩样（50 题） | 完成率 1.00 (CI 0.929–1.00) vs 0.72 (CI 0.583–0.825)；schema 合规 1.00 vs 0.82；internal 0 vs 9 | **confirmed**（CI 不重叠） |

| 2026-12 | RQ-02 向量 vs 词法（离线 embedder） | hit@3 0.6875 → 0.812，差值 +0.125，CI [0.000, 0.312] | inconclusive |
| 2026-12-08 | 回填：small 预训练（T4，1200 步 seq512） | 26,018 tok/s，795 s；loss 7.31 → 0.03（小语料过拟合） | confirmed（吞吐）/ 质量不可用 |
| 2026-12-08 | 回填：int8 PTQ（small 模型） | PPL 58.82 → 58.89（Δ +0.07），压缩 3.96x | confirmed |
| 2026-12-08 | 回填：RoPE 4096 外推 | 四种方法检索率全为 0（512/4096 同） | inconclusive（模型能力地板，非 RoPE 失效） |
| 2026-12-08 | 回填：step13/14 检查点兼容 | step12 `model` 键 vs step13 `model_state_dict` | refuted（架构不同，不能通用） |
| 2026-12-08 | 回填：2 卡 DDP（Kaggle） | TCPStore 连接 `localhost:12357` 超时 600s×2 | refuted（容器网络，需固定 rdzv 端点） |
| 2026-12-08 | 回填：CLIP 训练 device | 训练循环与 evaluate 均有 CPU 张量 → RuntimeError | refuted（两处 bug，已修） |
| 2026-12-08 | 回填 v4：对齐链路（T4） | RM acc 0.771；DPO 98 步；PPO/GRPO 各 40 步 | confirmed（机制可跑通） |
| 2026-12-08 | 回填 v5：DDP 旧代码 | 连 localhost:12357 超时（旧代码硬编码端口） | refuted（旧实现） |
| 2026-12-16 | DDP 复验（HEAD + v3 kernel） | T4×2 NCCL 正常；2 epoch，best Test Acc **95.1%** | **confirmed（Kaggle 双卡可用）** |
| 2026-12-16 | Step 23 cloud 全量（T4） | 1017 s；预训练 69,349 tok/s（2000 步/65.5M token）；int8 Δ+0.28 @3.94x；p95 253ms；NTK 4096 最优 132 | confirmed（指纹一致） |
| 2026-12-08 | RQ-01 结构化 vs 扁平记忆 | 0.90 vs 0.60，差值 +0.30，CI [0.00, 0.60] | inconclusive（方向为正，n=10） |
| 2026-12-08 | RQ-01b 独立 30 题 | 0.70 vs 0.467，差值 +0.233，CI [0.100, 0.400] | **confirmed** |
| 2026-12-17 | E5 多作用域记忆（30 题固定） | scoped 0.867 vs unscoped 0.467（+0.40，CI [0.233, 0.567]）vs flat 0.067（+0.80，CI [0.667, 0.933]）；冲突 2/2 | **confirmed**（合成语料） |
| 2026-12-08 | 设备数值对齐（同权重） | fp32 max\|Δlogit\| 3.7e-06、top-1 1.000；fp16 5.9e-03、0.996 | confirmed（fp32 可忽略） |
| 2026-12-08 | RQ-03 知识对象迁移 | 深链：对象 1 调用/成功率 1.0；基线预算足时 4 调用/1.0 | confirmed（仅证明复用省成本） |
| 2026-12-08 | RQ-02b 真实嵌入（bge-m3） | hit@3 0.688 → 1.000，差值 +0.312，CI [0.125, 0.562] | **confirmed**（瓶颈是组件） |
| 2026-12-14 | Step 29 GPU（T4） | 四臂与 CPU 一致（both 0.975）；预训练 44.6k tok/s，SFT 300 步 11.4s | confirmed（指纹核对一致） |
| 2026-12-14 | E1 领域续训 | 领域臂 671.4→262.1（−67%）；通用臂 793.7→367.9（−54%）；差异增益 +13.3pp | confirmed（基座欠训，两类都提升） |
| 2026-12-14 | E2 蒸馏（tiny→0.5M 学生） | 蒸馏 PPL 154.5 vs 基线 101.2；CE 差 −0.42，CI [−0.45, −0.40] | **refuted**（蒸馏显著更差） |
| 2026-12-17 | E2 复测（修正 KL/标签 shift，small 教师→0.51M，1000 步，T4） | 蒸馏 PPL 31.2 vs 基线 28.5；CE 差 +0.094，CI [0.075, 0.112]；教师 PPL 52.9（操纵检查失败） | **refuted**（教师验证集不更强） |
| 2026-12-18 | E2 复测 v2（WikiText-103 三方切分，有效教师门槛，3 seeds，T4） | 教师 PPL 5.129；gate CE −0.3345 CI [−0.3387,−0.3301]；test PPL 蒸馏 6.782 vs 基线 7.192；CE 差 −0.0588 CI [−0.0601,−0.0573]，3 seed 全 <0 | **confirmed** |
| 2026-12-19 | #23 在线学习（反馈→候选→门禁→回滚，CPU） | Round1 诱导 `(({a}+{b})*{c})`：eval 0.0→1.0 Δ+1.0 CI [1,1]，guard 0 回归 → promote；Round2 坏反馈诱导 `(({a}*{b})-{c})`：eval Δ−0.9，guard 12 回归 → reject；rollback 幂等、事件重放一致 | **confirmed**（合成任务+有界表达式空间） |
| 2026-12-20 | #21 领域蒸馏（IMDb + WikiText-103，共享 tokenizer，有效教师门槛，3 seeds，T4） | gate ΔCE −0.3467 CI [−0.3498,−0.3435]；H1 domain_kd vs domain_base ΔCE −0.0681 CI [−0.0694,−0.0668]；H2 domain_kd vs general_base ΔCE −0.4634 CI [−0.4697,−0.4572]；general test 回归 +0.4013 CI [0.3880,0.4141]（诊断） | **confirmed**（H1/H2，单领域单预算） |
| 2026-12-20 | #21b Replay 混合领域蒸馏（80/20，3 seeds，T4，完整可验证数据包） | 数据 8 SHA 与 #21 全匹配；gate 通过；benefit：general `replay−domain_kd` ΔCE −0.2522 CI [−0.2624,−0.2418]，回归 gap 缩小 62.8%；retention：domain `replay−domain_base` ΔCE −0.0248 CI [−0.0261,−0.0235]，仅保留 36.4% H1 效应（阈值 ≥80%） | **partial**（遗忘缓解通过；领域收益保留未达标） |
| 2026-12-21 | #21c Replay 10%（90/10，3 seeds，T4，完整可验证数据包） | 数据 8 SHA 匹配；gate 通过；benefit：general ΔCE −0.1695 CI [−0.1774,−0.1618]，gap 缩小 42.2%（<50%）；retention：domain ΔCE −0.0506 CI [−0.0519,−0.0492]，保留 74.3% H1（<80%） | **not_confirmed**（两项阈值均未过） |
| 2026-12-21 | #21d Late-Replay（前500步domain后500步20% replay，总10%，3 seeds，T4） | 数据 8 SHA 匹配；gate 通过；benefit：general ΔCE −0.2362 CI [−0.2450,−0.2273]，gap 缩小 58.8%（≥50%）；retention：domain ΔCE −0.0496 CI [−0.0510,−0.0483]，保留 72.9% H1（<80%） | **partial**（benefit 过；retention 未达） |
| 2026-12-21 | #21 Replay 系列收口（20% uniform / 10% uniform / late 10%） | 三档 benefit/retention：62.8%/36.4%（partial）、42.2%/74.3%（not_confirmed）、58.8%/72.9%（partial）；无策略同时满足 ≥50% 与 ≥80% | **已收口（停止该线，不再跑 GPU）**，见 `domain-replay-tradeoff.md` |
| 2026-12-21 | P0 已有 checkpoint/曲线 Pareto 检查 | 三档各 13 个 checkpoint 均只存最终 step1000；45/45 条 dev 曲线单调不增（replay_kd 的 domain/general dev 均降）；无中间权重可重评 | **未发现已有更优 checkpoint**（中间 test Pareto 未验证）；见 `domain-pareto-analysis.md` |
| 2026-12-21 | #22 参数隔离领域适配（协议冻结） | 四份协议文档 FROZEN（preregistration/metrics/experiment-matrix/data-contract）；未实现、未启动 GPU；基座/教师/数据 SHA 已冻结 | **FROZEN（待实现审查/GPU 授权）** |
| 2026-12-21 | #22 实现与 CPU 测试审查 | 核心 LoRA 注入/基座冻结/梯度隔离/OFF=基座/checkpoint/指标/校验脚本通过；6 项测试（5 pass+1 skip）；全量 657 passed, 1 skipped；**复查发现 P1/P2/P3 编排与 P2 rank/alpha 未实现、kernel 缺 `import os`、结果契约字段缺口、gate 未复用三 seed 归档、vocab 文档笔误（实测 1088）** | **Gate 3 未完全通过（待补全；未跑 GPU）** |
| 2026-12-21 | #22 Gate 3 补全与复审 | 补齐 P1/P2/P3 编排与 P2 (2,4)/(8,16) 诊断、P1/P2 仅诊断不产出最终 verdict、kernel `import os`、结果契约字段（`data_sha256`/`adapter_off_equals_base`/`gap_adapter` CI/`gap_reduction`/`delta_replay_vs_base`/`init_rng`）、三 seed gate 复用、verifier 严格冻结 SHA；真实 base×3/teacher checkpoint SHA 与加载验证；测试 9 项（8 pass+1 skip）；全量 **660 passed, 1 skipped** | **Gate 3 通过（CPU；未跑 GPU，待 Gate 4 授权）** |
| 2026-12-21 | #22 Gate 4 T4 实验（v2, commit 703e048） | 修复 version 1 LoRA device mismatch 后成功；操纵检查全过（drift=0、OFF==base 0.0）；**Benefit 通过**（general adapter_on−domain_kd ΔCE −0.233988 CI [−0.245108,−0.222385]；gap_adapter 0.167331；Benefit 58.3%）；**Retention 失败**（domain adapter_on−domain_base ΔCE +0.326603 CI [0.321835,0.331381]，ratio −4.796）；Interference_general +0.167331 positive_interference；Domain effect −0.068718；P2 r2/r8 仅诊断均未过 Retention；P4 verify ok=true；完整数据包归档 | **`partial`（Benefit 通过，Retention 失败；不追加 seeds/调参）** |
| 2026-12-22 | 最终验收/工程收尾 | `make smoke` 24/24 通过（CPU 约 25 分钟）；全量 pytest **662 passed, 0 skipped**；可选 ONNX 导出练习通过（tiny GPT `max|Δlogits| 1.27e-06`，TensorRT 仅 GPU 文档步骤）；本地清理旧 Kaggle 输出约 1.4GB；最终报告 `docs/guides/course-completion-report.md` | **通过**（无新增 GPU 实验；历史结果未改） |
| 2026-12-23 | 收尾项确认 | Step 16 真实 OpenAI-compatible judge smoke：OpenCode Go `deepseek-v4.1-flash`，3 pointwise + 1 pairwise 全 `method=openai` 无 fallback；Step 24 保持索引；全局 DoD 模板化；远端 Kaggle 资产保留；TensorRT 无运行时仅文档；研究未决项（P0 中间权重、#22 partial、Replay 停止、跨设备非逐位复现）作为 closed limitations | **已收口（无新 GPU 实验；历史结果未改）** |
| 2026-12-24 | Step 17 TensorRT 可选练习 | TensorRT 10.16.1.11 (cu12) + NVIDIA T600；tiny GPT ONNX full-forward → fp16 engine（792,676 B，构建 7.56s）；max|Δlogits| 1.90e-6，GPU 0.136ms vs ORT CPU 24.7ms（tiny 练习，非生产性能） | **已验证（可选练习；不入 CPU smoke/DoD）** |
| 2026-12-25 | P0-followup 预注册冻结 | 新预注册 FROZEN：三档 Replay `replay_kd` 中间 checkpoint（200/400/600/800/1000）Test Pareto；冻结教师/基线/判据（H_P0a 严格支配、H_P0b 双阈值、复现容差 1e-3）；未实现/未跑 GPU | **FROZEN（待实现审查/GPU 授权）** |
| 2026-12-25 | P0-followup 实现与 CPU 审查 | `domain_replay_p0.py`：三配置 replay_kd、200/400/600/800/1000 checkpoints、H_P0a/H_P0b/复现容差；`verify_p0_intermediate.py` + kernel + 9 tests（8 pass+1 skip）；Gate 3 通过；未跑 GPU | **Gate 3 通过（CPU；待 Gate 4 授权）** |
| 2026-12-25 | P0-followup T4 实验（v1, commit c60b42e） | 三档 replay_kd ×3 seeds ×5 checkpoints（200/400/600/800/1000）；807.5s；数据/教师/基线 SHA 全匹配，gate 通过；最终点复现 max_abs_diff 1.05e-5；**H_P0a=False（无严格支配）、H_P0b=False（无中间步双阈值）、无单轴改善**；所有中间步 domain/general CE 均差于最终 step1000 | **`not_confirmed`**（最终 step1000 两轴最优；P0 中间 checkpoint 问题关闭；90 块数组/45 ckpt SHA 已归档） |
| 2026-12-10 | RQ-03b 噪声轨迹归纳 | 30% 噪声下有效轨迹 0.667；模板与真值一致；OOD 1.00 vs 0.00 | confirmed（单骨架，预算构造） |
| 2026-12-08 | 回填 v7：CLIP（T4，300 步） | digit acc 0.879，caption R@1 0.299，loss 4.884→3.016 | confirmed（可跑通） |
| 2026-12-08 | 回填 v7：caption（冻结视觉，200 步） | exact-match 0.83，token acc 0.993，loss 1.997→0.021 | confirmed（可跑通） |

## 待登记


- RQ-3 知识对象留出增益
- RQ-4 小设备执行预算
- RQ-5 多 Agent 路由
