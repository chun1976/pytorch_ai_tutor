# #21c 10% Replay 混合领域蒸馏预注册：验证 partial trade-off 能否解除

> 在跑实验**之前**写死调度、判据、数据一致性与数据包标准；跑完只填结果，不改判据。
> 依据：#21b（20% replay）`partial`：benefit 通过（通用回归 gap 0.4013→0.1491，缩小 62.8%），
> 但 retention 仅保留 36.4% 的 H1 效应（要求 ≥80%）。旧 #21/#21b/E2 文件保持不可变。

## 1. 目标与假设

唯一变量：把 Replay 比例从 20% 降为 **10%**（10-step 循环中 1 步 general replay + 9 步 domain），
其余与 #21b 完全相同，检验能否同时满足：
- **benefit（遗忘缓解）**：通用 test 回归差距相对 20% 的 50% 目标仍满足预注册阈值；
- **retention（领域收益保留）**：保留 ≥80% 的 #21 H1 效应幅度。

## 2. 数据、教师与 4 臂

- 重建与 #21/#21b 完全相同的 IMDb + WikiText-103 + 共享 char tokenizer；8 个文件 SHA256
  必须匹配 `step29/results/domain_distill_provenance.json`（#21 provenance），不一致停止并写
  `verdict="data_mismatch"`；
- 同 T4 单内核、4 臂 × 3 seeds（42/43/44）+ 领域教师（`small` 9.86M，domain train 1200 步，
  batch16/seq256/lr3e-4/seed42，domain dev 选 `best.pt`）；
- 学生 0.51M（d128/2 层/GQA/ffn352），1000 步、batch 8、seq 128、lr 3e-4、AdamW、clip 1.0；
  臂：`domain_base`、`domain_kd`（α=0.5, T=2）、`replay_kd`、`general_base`；
- 有效教师门槛（domain dev）：教师 vs 3 个 `domain_base` 平均 CE，块级配对 bootstrap 2000 次；
  `mean<0 且 CI 上界<0` 才通过；失败 `verdict="manipulation_failed"`，不读 test。

## 3. 10% Replay 调度与损失

- 固定 10-step 循环：1000 步中 `step % 10 == 0` 为 general replay batch（共 100 步 = 10%），
  其余 900 步为 domain batch（90%）；
- 两条独立 RNG 流：`domain_rng = Random(seed)`（900 个 domain batch）、
  `general_rng = Random(seed + 10000)`（100 个 general batch）；
- 每个 batch 仍 8×129；domain batch：`0.5*CE + 0.5*T²*KL(student/T || domain_teacher/T)`，T=2；
  general replay batch：**只用纯 CE**；
- `replay_kd` 每 200 步记录 domain dev + general dev 曲线；其他臂记录各自 dev 曲线。

## 4. 评测与判定（阈值与 #21b 完全一致）

- 门槛通过后，12 个学生 + 教师在 domain test 与 general test 全量块（129 token 窗口、stride 128）
  评测；`mean_ce(arm, split)` 为该臂 3 seeds 全部块 CE 等权平均；
- `gap_domain = mean_ce(domain_kd, general_test) − mean_ce(general_base, general_test)`；
  `gap_replay = mean_ce(replay_kd, general_test) − mean_ce(general_base, general_test)`；
  `gap_reduction = 1 − gap_replay/gap_domain`（gap_domain > 0 才有定义）；
- **benefit**：general test `replay_kd − domain_kd` 块级配对 bootstrap 2000 次 95% CI 上界 <0，
  3 seeds 均值全 <0，且 `gap_replay ≤ 0.5 × gap_domain`；
- **retention**：domain test `replay_kd − domain_base` 95% CI 上界 <0，3 seeds 均值全 <0，
  且 `Δreplay_vs_base ≤ 0.8 × ΔH1_control`（`ΔH1_control = mean_ce(domain_kd) − mean_ce(domain_base)`）；
- **verdict**：benefit 且 retention → `confirmed`；仅 benefit → `partial`；
  general test 上 replay−domain_kd CI 下界 >0 → `refuted`；其余 → `not_confirmed`；
  数据不一致 → `data_mismatch`；gate 失败 → `manipulation_failed`；
- 另报告 `reference`（H1 control、replay vs general_base）、所有臂 domain/general PPL、per-seed Δ/CI。

## 5. 完整可验证数据包与文件（不改 #21b）

- 不修改 `domain_replay.py`、`domain_replay_kernel.py`、`verify_replay.py`、`tests/test_step29_replay.py`
  及 #21b 结果文件；
- 新增：
  - 预注册：本文件；
  - 代码：`step29/domain_replay10.py`（10-step 调度 + 同 schema 结果）、
    `step29/domain_replay10_kernel.py`（T4 内核 + provenance/manifest/checkpoints）、
    `tests/test_step29_replay10.py`；
  - 结果：`step29/results/domain_replay_10.json`、
    `step29/results/domain_replay_10_blocks.npz`（30 个原始 per-block CE 数组）、
    `domain_replay_10_provenance.json`、`domain_replay_10_manifest.json`、
    `domain_replay_10_teacher.json`；
  - 13 个学生/教师 checkpoint 保存到 Kaggle 输出 `domain_replay10_out/checkpoints/`，
    不提交 git，SHA256 写入 manifest；
- 验证命令（复用现有 verifier）：
  ```bash
  .env/bin/python step29/verify_replay.py \
    --result step29/results/domain_replay_10.json \
    --blocks step29/results/domain_replay_10_blocks.npz \
    --provenance step29/results/domain_replay_10_provenance.json \
    --check-fingerprints
  ```
  必须退出码 0，测试包含归档重算。

## 6. 停止条件、预算与文档

- 单次运行；不扫比例（不做 5% 或自适应 follow-up）；不追加 seeds；不改 α/T；不按 test 调参；
- 数据/下载失败、SHA mismatch、gate 失败按规则停止并归档；
- 预注册/代码/CPU 测试先提交；Kaggle 单卡 T4 单内核运行一次，预算 ≤30 分钟；
- 完成后同步：`RESEARCH_LOG.md`、`step29/README.md`、`step24/README.md`、`roadmap-matrix.md`、
  `curriculum-design.md`、`todo.md`、`大模型课程规划.md`、快速参考/FAQ/云 GPU 指南/AGENTS，
  以及 `docs/research/distillation-verifiable-data.md`；旧 #21/#21b/E2 只读保留。

## 7. 已知局限（事先声明）

- 仅测 10% 单比例、单领域 IMDb、单组 α=0.5/T=2；
- 10% replay 可能无法同时达到 50% 回归缓解与 80% 领域保留；任何结果（含 partial/not_confirmed）
  都如实归档，不包装为成功；
- 小模型/小语料/固定 1000 步结论不外推到真实工业模型。

---

## 结果（2026-12-21，Kaggle T4，单次运行）

结果：`step29/results/domain_replay_10.json`；**verdict = not_confirmed**（benefit 与 retention 均未达到预注册阈值）；训练+评测耗时 **848.8 s**（≤30 分钟）；重建数据 8 个 SHA256 与 #21 provenance **全部匹配**（`data_match.all_match=true`）。

### 1. 数据、门槛与调度

- 数据 SHA 与 #21 provenance 完全一致；共享 tokenizer/domain/general 切分同 #21；
- 教师：9,859,968 参数，1200 步，domain dev best loss 1.4873；
- 教师门槛（domain dev，3,125 块）：`teacher − domain_base_mean` ΔCE **−0.346687**，CI **[−0.349784, −0.343527]** → 通过；
- 调度：1000 步中 900 domain batch + 100 general replay batch（10%），
  `domain_rng=Random(seed)`、`general_rng=Random(seed+10000)`；domain batch KD α=0.5/T=2，general batch 纯 CE；
- 12 个学生（4 臂 × 3 seeds，508,544 参数）+ 教师评测 domain/general test（3,121 / 3,136 块）。

### 2. Benefit（遗忘缓解，general test）

| seed | replay_kd PPL | domain_kd PPL | ΔCE（replay − domain_kd） | 95% CI |
|---|---|---|---|---|
| 42 | 9.213 | 10.980 | −0.175466 | [−0.183066, −0.168140] |
| 43 | 9.056 | 10.751 | −0.171603 | [−0.180120, −0.163140] |
| 44 | 9.381 | 11.024 | −0.161404 | [−0.169651, −0.153353] |
| **合并** | **9.216（均值）** | **10.918（均值）** | **−0.169491** | **[−0.177415, −0.161806]** |

- 3 seeds 均值全 <0、CI 上界 <0，方向正确；但
  `gap_domain = 0.401319`，`gap_replay = 0.231828`，
  `gap_reduction = 0.422334`（**42.2% < 50%**）→ **benefit = failed**。

### 3. Retention（领域收益保留，domain test）

| seed | replay_kd PPL | domain_base PPL | ΔCE（replay − base） | 95% CI |
|---|---|---|---|---|
| 42 | 6.217 | 6.599 | −0.059670 | [−0.061607, −0.057712] |
| 43 | 6.079 | 6.380 | −0.048290 | [−0.050186, −0.046555] |
| 44 | 6.228 | 6.507 | −0.043752 | [−0.045717, −0.041854] |
| **合并** | **6.174（均值）** | **6.495（均值）** | **−0.050571** | **[−0.051893, −0.049236]** |

- 3 seeds 均值全 <0、CI 上界 <0；但 `ΔH1_control = −0.068102`，
  预注册阈值 `Δreplay_vs_base ≤ 0.8 × ΔH1_control = −0.054482`；
  实际 `−0.050571` 保留 **74.3%** 的 H1 效应（`0.050571/0.068102 ≈ 0.7426`），
  仍未达到 ≥80% → **retention = failed**。

### 4. 其他臂 PPL

| 模型 | domain test PPL | general test PPL |
|---|---|---|
| teacher | 4.616 | 8.498 |
| domain_base | 6.495 | 11.074 |
| domain_kd | **6.067** | 10.918 |
| replay_kd | 6.174 | **9.216** |
| general_base | 9.644 | **7.309** |

### 5. 判定与解释

- 10% replay 把领域 H1 效应保留从 20% 时的 36.4% 提高到 **74.3%**，但通用回归差距缩小从
  20% 时的 62.8% 降到 **42.2%**；两项预注册阈值均未通过 → **verdict = `not_confirmed`**；
- 结合 #21b：在 `{10%, 20%}` 两档中，10% 更接近保留目标、20% 满足遗忘缓解目标，但
  **没有一档同时满足 benefit（≥50% gap 缩小）与 retention（≥80% H1 保留）**；
  若继续需要新预注册（如 15% 或课程式 replay），不能把本结果包装成 confirmed；
- 完整可验证数据包：`domain_replay_10_blocks.npz`（30 个原始 per-block CE 数组，
  SHA256 `395351c2d947e9b00fee0880a6ff37822e1f71efe94aa9c6523f48f68f27356d`）、
  provenance（data_match=true、指纹/命令/产物 SHA）、manifest（13 checkpoint SHA/T4 环境）、
  教师 JSON；`verify_replay.py` 传入 `domain_replay_10_*` 路径 + `--check-fingerprints` 退出 0；
  checkpoints 位于 Kaggle 输出 `domain_replay10_out/checkpoints/`（不提交 git）。
