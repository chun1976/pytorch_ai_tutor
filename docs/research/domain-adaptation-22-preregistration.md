# #22 预注册（协议澄清稿）：Parameter-Isolated Domain Adaptation

> **状态：FROZEN（2026-12-21 冻结）——尚未实现、尚未启动 GPU（冻结后进入实现与测试审查）。**
> 先确认本协议并冻结后，才允许写实现代码/启动训练；不得先实现再倒推判据。
> 实现与 CPU 测试审查见 `domain-adaptation-22-implementation-review.md`（Gate 3 通过；Gate 4 T4 运行完成 2026-12-21）；结果见 `domain-adaptation-22-results.md`（verdict `partial`）。
> 历史 #21b/#21c/#21d 的结果、阈值与结论不可修改；P0 的局限性（Dev 曲线单调不下降
> 不能解释为 Test Pareto 最优已证明）保留在研究记录中。

## 1. 研究问题与边界

- **#21 已完成的结论**：静态 Replay 比例与简单时间重排存在 Benefit–Retention 权衡，
  已测试的三档（uniform 20% / uniform 10% / late 10%）均未同时满足
  benefit≥50% 与 retention≥80%；该线已收口（见 `domain-replay-tradeoff.md`）。
- **#22 的新问题**：把研究重点从“数据分布 Replay”转到**参数更新空间隔离**——
  冻结已验证的通用学生基座，仅训练领域 LoRA 适配器，是否能在保持通用能力的同时获得领域能力？
- **不预设 LoRA 一定成功**：H1/H2/H3 都可能被证伪或 inconclusive；
  `partial`/`not_confirmed`/`manipulation_failed` 都是合法结果。
- **不做**：其他 Adapter 变体、大规模 LoRA 超参搜索、模型权重在线更新、灰度流量/部署管线。

## 2. 研究假设

- **H1（机制/操纵检查）**：冻结通用学生模型的基座参数，仅通过领域 LoRA 更新，可以减少领域
  训练对通用能力的参数干扰。操作化：训练前后基座全部非 LoRA 参数 SHA256 不变、只有 LoRA 参数
  有梯度/更新、Adapter OFF 输出与基座完全一致。
- **H2（主双阈值）**：在 Benefit 不低于 50% 的前提下，领域适配器能够使 Retention 达到 80%。
  操作化公式见 `domain-adaptation-22-metrics.md`；两阈值必须同时满足才 `confirmed`。
- **H3（行为干扰）**：Adapter 启用状态下仍可能产生通用任务干扰，参数冻结不等于行为保持。
  操作化：比较同一冻结基座在 Adapter OFF 与 Adapter ON 下的通用 test 表现（Interference），
  区分“基座权重遗忘”与“适配器行为干扰”。

## 3. 冻结项：Base Model / Teacher / 数据

### 3.1 Base Model（必须精确到 SHA256）

- 来源：**#21b `general_base` 三个 seed 对应 checkpoint**（不用 #21c/#21d 的 checkpoint，
  因为三者 SHA 不同）；Kaggle 输出 `waynechun/torch-ai-tutor-domain-replay` 的
  `domain_replay_out/checkpoints/`：
  - `general_base/seed42.pt` SHA256 `1f59b382abd7622929d6ad5edefdaec77d5c9000e83e87a1c463c07663241295`（2,173,373 bytes）
  - `general_base/seed43.pt` SHA256 `d262da52875ff1b0d6b275797df8c0179619c9a1f95845b000fb4a6f2432ce57`（2,173,373 bytes）
  - `general_base/seed44.pt` SHA256 `c7eda5ef87ed1632285d6c99f740de5e5a60ab7963779870f0fd56ef738d1665`（2,173,373 bytes）
- 基座配置：step29 学生 GPT，约 508,544 参数（d128 / 2 层 / GQA 4:2 / ffn 352 / vocab 1088 /
  max_seq_len 256）；对应 seed 的基座仅作为该 seed 的冻结初始权重。
  （勘误 2026-12-21：原文误写 vocab 1076；#21 tokenizer SHA 实测 len=1088，与 #21
  `student_params=508,544` 一致；不改变任何冻结 SHA/输入/阈值。）
- 数据一致性：IMDb/WikiText/共享 char tokenizer 8 个文件 SHA256 必须匹配 #21 provenance
  （见 `domain-adaptation-22-data-contract.md`）；不一致 → `integrity_failed`。

### 3.2 领域教师（固定 #21b checkpoint）

- 使用 #21b 领域教师 `small`（9,859,968 参数，1200 步，seed42，domain dev 选 best）：
  `teacher/seed42_best.pt` SHA256
  `d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98`（118,774,417 bytes），
  路径 `waynechun/torch-ai-tutor-domain-replay` / `domain_replay_out/checkpoints/teacher/seed42_best.pt`；
- 有效教师门槛沿用 #21b 已通过结果（domain dev ΔCE −0.346687 CI [−0.349784, −0.343527]）；
  用 #21b 归档 gate 数组重新核对；教师不重新训练，避免引入额外变化。

## 4. 冻结项：LoRA 配置与训练

- **Adaptation**：仅 LoRA；不同时测试其他 Adapter。
- **参数隔离**：基座全部参数冻结（embedding / attention 原权重 / W_o / FFN / norm / lm_head）；
  仅 LoRA 的 A/B 矩阵可训练。Adapter 有 ON/OFF 开关：OFF 必须逐位等价于基座前向。
- **Target Modules**：每层 attention 的 `W_q`、`W_k`、`W_v`（沿用 Step 11 LoRA 目标约定）；
  不注入 `W_o` 与 FFN（首轮固定，不扩大搜索空间）。
- **LoRA Config**（固定，不扫参）：
  - rank `r = 4`，alpha `α = 8.0`（scale = α/r = 2），dropout `0.1`；
  - 初始化：A 使用 Kaiming uniform / B 全零（标准 LoRA，B 初始为 0，使初始 ON=OFF）；
  - 预期可训练参数约 5,120 / 508,544（约 1.01%），实际值记录在结果中。
- **Training**（固定）：
  - 数据：仅 IMDb `domain train`（不混 replay、不使用 general train/test 参与训练）；
  - Loss：与 #21 `domain_kd` 相同——`0.5*CE + 0.5*T²*token_mean_KL(student/T || domain_teacher/T)`，
    `T=2`；教师 `eval()` + `no_grad()`；BOS/EOS 口径与 #21 相同；
  - 优化器：AdamW，仅优化 LoRA 参数；`lr=3e-4`（与 #21 全参学生一致，隔离优化学习率差异），
    weight decay 默认 0.01；batch 8、seq 128、1000 步、clip_grad_norm 1.0、无 scheduler；
  - seeds：**42, 43, 44**；每 200 步记录 domain dev 与 general dev CE 曲线（Adapter ON，仅诊断）。

## 5. 评测条件与指标

- **三条件**（同一冻结基座/同一数据块）：
  1. **Base / Adapter OFF**：基座原样、LoRA 禁用；
  2. **Base / Adapter ON**：基座 + 训练后的 LoRA 启用；
  3. **Domain / Adapter ON**：即 ON 模型在 domain test 上评测（领域能力）。
- 评测集：domain test（3,121 块）与 general test（3,136 块），129-token 窗口/stride 128 全量块；
  所有模型 `eval()` + `no_grad()`；PPL = `exp(mean(CE))`（仅报告）。
- 基线参考：直接使用 **#21b 已归档原始块数组**（`step29/results/domain_replay_blocks.npz`）中的
  `domain_base` / `domain_kd` / `general_base` 三臂；不重训、不改写。
- **Benefit / Retention / Interference 精确定义**见 `domain-adaptation-22-metrics.md`。
- **H1 操纵检查**（先于统计判定）：基座非 LoRA 参数 SHA 前后一致、仅 LoRA 可训练且有梯度、
  Adapter OFF 输出与基座一致、数据/基座/教师 SHA 匹配；失败 → `manipulation_failed`。
- **H2 成功判据**：
  - **Benefit**：`gap_adapter ≤ 0.5 * gap_domain`（≥50% 回归缓解）且 general test 上
    `adapter_ON − domain_kd` 配对 CI 上界 <0、3 seeds 均 <0；
  - **Retention**：domain test 上 `adapter_ON − domain_base` 配对 CI 上界 <0、3 seeds 均 <0，
    且 `Δ_adapter_vs_base ≤ 0.8 * ΔH1_control`（≥80% H1 效应）；
  - Benefit 与 Retention 同时满足 → `confirmed`；仅 Benefit → `partial`；
    其余按 metrics 文档的 verdict 规则（`not_confirmed` / `refuted` / `manipulation_failed` /
    `integrity_failed`）。
- **H3 报告**：必须报告 `Interference_general = CE_ON − CE_OFF` 的逐块均值/95% CI/per-seed、
  Adapter OFF/ON 的 general/domain PPL、`Interference_domain`（领域增益）；按 CI 分类为
  `positive_interference` / `no_detectable_interference` / `negative_interference`；
  不把 Interference 等同于 Retention，也不因冻结基座而假定行为保持。

## 6. 成功 / 失败判据与停止规则

| 结果 | 标签 |
|---|---|
| 数据/基座/教师 SHA 不匹配、OFF 与基座不一致 | `integrity_failed`（停止） |
| 基座参数变化/非 LoRA 参数有梯度/冻结失败 | `manipulation_failed`（停止） |
| Benefit 且 Retention 同时满足 | `confirmed` |
| Benefit 满足、Retention 不满足 | `partial` |
| Benefit 方向相反（adapter_ON 在 general test 显著差于 domain_kd，CI 下界>0） | `refuted` |
| 其他（含两阈值未同时满足） | `not_confirmed` |

- 停止条件：不修改阈值、不追加 seeds、不扫 rank/alpha 后挑最好；P1/P2 失败按
  `domain-adaptation-22-experiment-matrix.md` 的 gate 停止；
- 预注册冻结前不写实现、不启动 GPU；所有结果需完整可验证数据包（见 data contract）。

## 7. 已知局限（事先声明）

- 仅 IMDb 领域、0.51M 小基座、char-level、1000 步、单组 LoRA 配置（r=4/α=8/dropout=0.1，
  W_q/W_k/W_v）；结论不外推到更大模型或真实工业场景；
- 冻结基座不自动保证行为保持：Adapter ON 可能通过激活变化产生通用任务干扰（H3 将实测）；
- 本实验不测 merge/灰度、不测其他 Adapter、不做超参搜索；P2 仅作预注册容量诊断，不改变主配置；
- 若 P0 未覆盖的中间 checkpoint Pareto 问题未解决，本实验仍只比较最终 checkpoint。

## 8. 交付物（实现阶段才创建）

- 协议文档：本文件、`domain-adaptation-22-metrics.md`、
  `domain-adaptation-22-experiment-matrix.md`、`domain-adaptation-22-data-contract.md`；
- 未来实现（未开始）：`step29/domain_adapt22.py`、`step29/domain_adapt22_kernel.py`、
  `step29/verify_domain_adaptation22.py`、`tests/test_step29_domain_adapt22.py`；
- 未来结果（未开始）：`step29/results/domain_adapt22.json`、
  `domain_adapt22_blocks.npz`、provenance/manifest/adapter checkpoints；
- 同步：`RESEARCH_LOG.md`、`todo.md`、`roadmap-matrix.md`、`docs/research/README.md`。

---

## 结果（未运行）

待协议冻结确认 → 实现审查 → GPU 授权 → 运行后填写。
