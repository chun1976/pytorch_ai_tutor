# P0-followup 预注册：Replay 中间 checkpoint 的 Test Pareto 验证

> **状态：FROZEN（2026-12-25 确认冻结）——尚未实现、尚未启动 GPU；冻结后进入实现与 CPU 测试审查，GPU 需另行授权。**
> 本文件回答 P0 遗留问题：`#21b/#21c/#21d` 只保存最终 step1000 checkpoint；中间步只有
> dev 曲线数值，没有权重，因此无法验证“中间 checkpoint 在 test 上是否有更优 Pareto 点”。
> 本实验用**新训练**补存中间权重并做 test 评估；不修改任何历史 #21/#21b/#21c/#21d/E2/#22
> 的结果、阈值或结论。确认并冻结后才允许实现/启动 GPU。

## 1. 研究问题与假设

- **RQ-P0**：在冻结的 `#21b/#21c/#21d` Replay 配置下，训练过程中的中间 checkpoint
  （step 200/400/600/800）是否存在比最终 step1000 更好的 test Pareto 点（Benefit–Retention 折中）？
- **H_P0a（严格 Pareto 支配）**：至少存在一个配置 `c ∈ {uniform20, uniform10, late10}` 与一个
  中间步 `t ∈ {200,400,600,800}`，使 `replay_kd(t)` 在 `domain_test` 与 `general_test` 上的
  CE 同时严格低于本次训练的最终 `replay_kd(1000)`：
  - 两个 split 的逐块配对 bootstrap 2000 次 95% CI 上界均 `<0`；
  - 3 个 seed 的逐 seed 平均 ΔCE 在两个 split 上均 `<0`；
  - 即两轴同时变好（不要求同时达到 #21 阈值）。
- **H_P0b（中间步达到双验收阈值）**：至少存在一个配置 `c` 与中间步 `t<1000`，按 #21b/c/d
  冻结的 Benefit/Retention 定义**同时**满足：
  - Benefit：`gap_replay(t) ≤ 0.5 × gap_domain`（回归差距缩小 ≥50%），且 general test
    `replay_kd(t) − domain_kd` 的逐块配对 bootstrap 95% CI 上界 `<0`、3 seeds 均 `<0`；
  - Retention：`Δ_replay_vs_base(t) ≤ 0.8 × ΔH1_control`（保留 ≥80% H1 效应），且 domain test
    `replay_kd(t) − domain_base` 的 95% CI 上界 `<0`、3 seeds 均 `<0`；
  - 且同一配置的最终 `replay_kd(1000)` 不满足上述双阈值（验证“中间点改善 #21 收口结论”）。
- **不预设结论**：中间步可能更差、只在单轴改善、或与最终点落在同一 Pareto 前沿；
  `confirmed` / `partial` / `not_confirmed` 都合法。

## 2. 冻结数据、教师与基线

### 2.1 数据（与 #21/#21b/#21c/#21d/#22 完全相同，8 个文件 SHA256 必须匹配）

| 逻辑文件 | SHA256 |
|---|---|
| `domain/train.txt` | `98d1bdce460bd645f4b548156e3cf648cf095caa80c0d09edfdebf289b8eb16c` |
| `domain/dev.txt` | `fde7a5022187a083b2955765d3ad8d1b8f3677072aa72fd6ef173580cb23c070` |
| `domain/test.txt` | `2b6ddc44d632366e20bf867f99aea2be3735a1922c8d1b76786fd42b567489df` |
| `general/train.txt` | `25bc9abcb8c765e599efd0e82bc77d5296fc2d0ad2f7fdbe7a18adc99002b71f` |
| `general/dev.txt` | `96bdc533065bd5fc653f0beaf89d827599babbc47df2b08bd261ef8efd9e5f2a` |
| `general/test.txt` | `4e9abad4f4879eec5dcc87eb9c776672305a470e103fc903c5f6c60cc3af9320` |
| `tokenizer.json` | `9d58f0e00a308e61769a216ff572baae17f4c6fe45e058d539ba2e92e36193d5` |
| `shared_train.txt` | `81ef9f63cae8cf4b2509bbdf84b14cc22e9576adbcec38afb68dee3f5eb2d1ab` |

- 重建流程沿用 `step29/domain_corpus.py` + `step18/build_corpus.py` + `step12/tokenizer.py`；
  任一 SHA 不一致 → `integrity_failed`，停止，不训练/不读 test。
- 数据来源/切分见 `docs/research/domain-distillation.md` 与 `domain-adaptation-22-data-contract.md`。

### 2.2 每个配置的冻结教师（来自对应实验 Kaggle 输出的 `teacher/seed42_best.pt`）

| 配置 | Kernel | 教师路径（Kaggle 输出） | 教师 SHA256 | 字节 |
|---|---|---|---|---|
| #21b uniform20 | `waynechun/torch-ai-tutor-domain-replay` | `domain_replay_out/checkpoints/teacher/seed42_best.pt` | `d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98` | 118,774,417 |
| #21c uniform10 | `waynechun/torch-ai-tutor-domain-replay10` | `domain_replay10_out/checkpoints/teacher/seed42_best.pt` | `6e2d64e65aa8a102b0d1b66166876d7e575713fb722cbf8f285376d60defa9b7` | 118,774,417 |
| #21d late10 | `waynechun/torch-ai-tutor-domain-replay-late` | `domain_replay_late_out/checkpoints/teacher/seed42_best.pt` | `d4c72a27b36c30370df3e419692c29b098d09dcea7c34f6d2a21f1811041aee1` | 118,774,417 |

- 教师**不重新训练**；每个配置使用它当年对应的教师 checkpoint 以保证轨迹可比；
- 归档的教师 gate 必须为 `passed=true`（3125 块；参考 #21b ΔCE −0.346687 CI [−0.349784, −0.343527]）；
  gate 失败 → `manipulation_failed`，停止。

### 2.3 每个配置的冻结基线原始块（只读，不重训基线臂）

| 配置 | 基线 blocks 文件 | SHA256 | 字节 |
|---|---|---|---|
| #21b uniform20 | `step29/results/domain_replay_blocks.npz` | `a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855` | 375,882 |
| #21c uniform10 | `step29/results/domain_replay_10_blocks.npz` | `395351c2d947e9b00fee0880a6ff37822e1f71efe94aa9c6523f48f68f27356d` | 375,967 |
| #21d late10 | `step29/results/domain_replay_late_blocks.npz` | `d78f7b560a4a61dbd83d1e2013be70934d446c2ba4488c6c56e5bb971c2097b7` | 375,790 |

- 每个配置使用**自己的**归档基线块中的 `domain_base`、`domain_kd`、`general_base`
  （以及 gate 键）；不跨配置混用，不修改这些文件；
- 只重训 `replay_kd` 臂（9 个模型），因为本问题只针对 Replay 轨迹的中间 checkpoint。

## 3. 冻结训练配置与 checkpoint 调度

- 学生：`distill.build_student` 约 0.51M（d128/2 层/GQA/ffn352/vocab 1088）；seeds **42/43/44**；
- 1000 步、batch 8、seq 128、lr 3e-4、AdamW、weight decay 0.01、clip 1.0、无 scheduler；
- Loss 与 #21b/c/d 完全一致：
  - domain batch：`0.5*CE + 0.5*T²*token_mean_KL(student/T || teacher/T)`，`T=2`；
  - general replay batch：纯 CE；
- 每个配置保留原 Replay 调度与 RNG 流：
  - #21b：`step % 5 == 0` 为 general replay（200 步），其余 800 步 domain；
  - #21c：`step % 10 == 0` 为 general replay（100 步），其余 900 步 domain；
  - #21d：step 1..500 全 domain；step 501..1000 中 `step % 5 == 0` 为 general replay（共 100 步），其余 domain；
  - `domain_rng = random.Random(seed)`，`general_rng = random.Random(seed + 10000)`；
- **中间 checkpoint 保存**：每个模型在 step **200, 400, 600, 800, 1000** 保存完整权重
  （如 `step{step}.pt`）；每个保存点同时记录 `domain_dev` 与 `general_dev` CE 曲线；
- 共 3 配置 × 3 seeds × 5 checkpoint = 45 个学生 checkpoint（约 2.17MB/个，Kaggle 输出保存、不提交 git）；
- 训练/评测代码新建（如 `step29/domain_replay_p0.py`），复用 #21b/c/d 的 loss/调度/数据/评测函数；
  不修改旧 `domain_replay*.py` 与旧结果。

## 4. 评测与统计判据

### 4.1 Test 评测（所有 5 个 checkpoint）

- 训练完成并通过完整性检查后，对每个配置/seed/checkpoint 在 `domain_test`（3121 块）与
  `general_test`（3136 块）上评测；129-token 窗口、stride 128、全量块、`eval()` + `no_grad()`；
- 每块 CE 保存为 float64 原始数组；PPL = `exp(mean_ce)` 仅报告；
- 区块级配对 bootstrap：2000 次、seed=42、2.5%/97.5% 分位（与 #21b/c/d 相同）。

### 4.2 相对冻结基线的指标（与 #21b/c/d 完全一致）

对每个 checkpoint `t ∈ {200,400,600,800,1000}`：

- `gap_domain`（固定）= `mean_ce(domain_kd, general_test) − mean_ce(general_base, general_test)`；
- `gap_replay(t)` = `mean_ce(replay_kd(t), general_test) − mean_ce(general_base, general_test)`；
- `Benefit(t)` = `1 − gap_replay(t) / gap_domain`（`gap_domain > 0` 才有定义）；
- `Δ_replay_vs_base(t)` = `mean_ce(replay_kd(t), domain_test) − mean_ce(domain_base, domain_test)`；
- `ΔH1_control` = `mean_ce(domain_kd, domain_test) − mean_ce(domain_base, domain_test)`；
- `Retention(t)` = `Δ_replay_vs_base(t) / ΔH1_control`；
- 每个 `t` 都报告：per-seed Δ/95% CI、pooled Δ/95% CI、PPL、Benefit/Retention、
  general `replay_kd(t) − domain_kd` 配对 CI、domain `replay_kd(t) − domain_base` 配对 CI。

### 4.3 H_P0a / H_P0b 判定

- **H_P0a 成立**：存在配置 `c`、中间步 `t<1000`，满足：
  - `domain_test`：`replay_kd(t) − replay_kd(1000)` 的逐块配对 bootstrap 2000 次 95% CI 上界 `<0`，
    且 3 个 seed 均值全 `<0`；
  - `general_test`：同样 CI 上界 `<0` 且 3 个 seed 均值全 `<0`。
- **H_P0b 成立**：存在配置 `c`、中间步 `t<1000`，按 §4.2 同时满足：
  - Benefit：`gap_replay(t) ≤ 0.5 × gap_domain`，general `replay_kd(t) − domain_kd` CI 上界 `<0`，
    3 seeds 均 `<0`；
  - Retention：`Δ_replay_vs_base(t) ≤ 0.8 × ΔH1_control`，domain `replay_kd(t) − domain_base`
    CI 上界 `<0`，3 seeds 均 `<0`；
  - 且同配置最终 `t=1000` 不满足上述双阈值。
- 另报告每个配置的完整 5 点 `(Benefit, Retention)` 轨迹表与 dev/test 曲线，便于检查是否只是
  单轴改善或落在同一 Pareto 前沿。

### 4.4 最终 verdict 与失败码

| 条件 | verdict |
|---|---|
| 任一数据/教师/基线 SHA 不一致，或归档 gate 未过 | `integrity_failed` / `manipulation_failed`（停止） |
| 本次 step1000 与归档 `replay_kd` 最终块差异超容差（见 §4.5） | `reproduction_failed`（停止，不解释中间点） |
| H_P0a 或 H_P0b 成立（分别记录 `dominance` / `dual_threshold` 标志） | `confirmed` |
| 上述均不成立，但存在配置/中间步在 domain 或 general 单轴显著优于最终（CI 上界 <0 且 3 seeds 均 <0） | `partial` |
| 其他 | `not_confirmed` |

### 4.5 最终点复现性检查

- 本次 `replay_kd(step1000)` 的 test per-block CE 与对应归档 `replay_kd` 最终块比较：
  - 所有配置/seed/split 的 `max_abs_diff ≤ 1e-3` 且 `|mean_ce_delta| ≤ 1e-3` 视为复现通过；
  - 超出 → `reproduction_failed`（提示代码/教师/配置/数据不一致，不能把新轨迹中间点当作旧轨迹结论）；
- 不要求逐位一致（设备/算子存在 ~1e-6 级差异），阈值按历史同环境复跑差异留出余量。

## 5. 停止条件、预算与执行门禁

- **单次运行**：不追加 seeds、不扫 replay 比例、不改 α/T、不按 test 结果选 checkpoint/配置；
- 先提交本预注册并冻结，再实现代码/CPU 测试/审查；Gate 通过后，Kaggle **单卡 T4 单内核运行一次**；
- 训练+评测预算 **≤30 分钟**；超出/失败如实归档；不重试用不同配置；
- 数据/教师/基线 SHA 任一不匹配立即停止；教师 gate 未过停止；复现性检查失败停止；
- 不修改 #21/#21b/#21c/#21d/#22/E2 历史结果、阈值、代码与数据包。

## 6. 产物与可验证数据包（实现阶段才创建）

- 本预注册：`docs/research/p0-intermediate-checkpoint-preregistration.md`；
- 未来代码：`step29/domain_replay_p0.py`、`step29/domain_replay_p0_kernel.py`、
  `step29/verify_p0_intermediate.py`、`tests/test_step29_p0_intermediate.py`；
- 未来结果：
  - `step29/results/p0_intermediate.json`（verdict、H_P0a/H_P0b、5 个 checkpoint 的完整指标/CI、
    per-seed、dev_curves、复现性检查、配置、provenance）；
  - `step29/results/p0_intermediate_blocks.npz`：3 配置 × 3 seeds × 5 checkpoints × 2 splits
    的原始 per-block CE 数组（90 个数组，float64；键形如
    `test/{config}/seed{seed}/step{step}/{split}`）；
  - `p0_intermediate_provenance.json` / `p0_intermediate_manifest.json`：
    数据/教师/基线 SHA、代码指纹、命令、环境、全部产物/45 个 checkpoint SHA256；
  - checkpoints 保存在 Kaggle 输出（不提交 git），manifest 记录拉取路径与 SHA256；
- 验证脚本从 `.npz` + 冻结基线块重算所有指标/verdict 并核对 SHA；配套 CPU 测试包含归档重算。

## 7. 事先声明的局限

- 只重训 `replay_kd` 臂并评估其 5 个 checkpoint；不重训 `domain_base/domain_kd/general_base`
  的中间权重，因此不覆盖“基线臂中间 checkpoint”的 Pareto（沿用最终基线作为冻结参照）；
- 只覆盖已冻结的 #21b/c/d 三种 Replay 配置、单领域 IMDb、0.51M 学生、1000 步、单组 α/T；
- 中间 checkpoint 的 test 评估仍是同一批冻结数据，结论不外推到更大模型/真实场景；
- GPU 训练有 ~1e-6 级非确定性；若复现容差失败按 `reproduction_failed` 处理，不强行解释；
- 本预注册已 FROZEN（2026-12-25）；实现与 CPU 测试审查通过、并另行获得 GPU 授权后才可启动实验。

---

## 已冻结的决策（2026-12-25 确认）

1. **覆盖三档配置**（#21b uniform20、#21c uniform10、#21d late10）的 `replay_kd` 中间 checkpoint（不只做一档）；
2. **checkpoint 步点固定为 200/400/600/800/1000**（与既有 dev 曲线采样一致），不加更细步点；
3. **最终点复现容差**：`max_abs_diff ≤ 1e-3` / `mean_ce_delta ≤ 1e-3`；
4. **预算与停止规则**：单 T4 内核 ≤30 分钟、不追加 seeds/配置、不按 test 调参；失败如实归档。

冻结后顺序：实现 + CPU 测试审查（Gate 3）→ 另行 GPU 授权 → 单次 T4 运行 → 归档与文档同步。
