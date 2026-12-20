# #21d Late-Replay 课程预注册：先领域 KD 后 20% Replay（总预算 10%）

> 在跑实验**之前**写死课程调度、判据、数据一致性与数据包标准；跑完只填结果，不改判据。
> 依据：#21b（20% uniform replay）`partial`：gap 缩小 62.8%、领域 H1 保留 36.4%；
> #21c（10% uniform replay）`not_confirmed`：gap 缩小 42.2%、领域 H1 保留 74.3%。
> 10% 档 retention 已低于 80%，20% 档 retention 仅 36.4%；本实验改变 replay 的**时间分布**
> 而非总预算：前 500 步纯 domain KD，后 500 步混入 20% replay（总 100 general batch = 10%）。

## 1. 目标与假设

- **H1（benefit）**：general test 上 `replay_kd(late) − domain_kd` 显著更低（CI 上界 <0，
  3 seeds 均 <0），且 `gap_replay ≤ 0.5 × gap_domain`（通用回归差距缩小 ≥50%）；
- **H2（retention）**：domain test 上 `replay_kd(late) − domain_base` 显著更低（CI 上界 <0，
  3 seeds 均 <0），且 `Δreplay_vs_base ≤ 0.8 × ΔH1_control`（保留 ≥80% H1 效应）；
- 与 #21b/#21c 相同阈值；不因历史结果调整。

## 2. 数据、教师与 4 臂

- 重建与 #21/#21b/#21c 相同的 IMDb + WikiText-103 + 共享 char tokenizer；8 个文件 SHA256
  必须匹配 `step29/results/domain_distill_provenance.json`，不一致停止并写 `verdict="data_mismatch"`；
- 同 T4 单内核、4 臂 × 3 seeds（42/43/44）+ 领域教师（`small` 9.86M，domain train 1200 步，
  batch16/seq256/lr3e-4/seed42，domain dev 选 `best.pt`）；
- 学生 0.51M（d128/2 层/GQA/ffn352），1000 步、batch 8、seq 128、lr 3e-4、AdamW、clip 1.0；
  臂：`domain_base`、`domain_kd`（α=0.5, T=2）、`replay_kd`（Late-Replay）、`general_base`；
- 有效教师门槛（domain dev）：教师 vs 3 个 `domain_base` 平均 CE，块级配对 bootstrap 2000 次；
  `mean<0 且 CI 上界<0` 通过；失败 `manipulation_failed`，不读 test。

## 3. Late-Replay 调度与损失

- 总步数 1000：
  - **Phase 1（step 1..500）**：全部为 domain KD batch（500 个）；
  - **Phase 2（step 501..1000）**：`step % 5 == 0` 为 general replay batch（505, 510, …, 1000，
    共 100 个），其余 400 步为 domain KD batch；
  - 合计 900 domain batch + 100 general replay batch（总 replay 预算 10%）；
- 两条独立 RNG 流：`domain_rng = Random(seed)`（900 个 domain batch）、
  `general_rng = Random(seed + 10000)`（100 个 general batch）；与 #21c uniform 10% 使用相同
  批次集合，只改变顺序（先 500 domain，再混合 500）；
- 每个 batch 仍 8×129；domain batch：`0.5*CE + 0.5*T²*KL(student/T || domain_teacher/T)`，T=2；
  general replay batch：**只用纯 CE**；
- `replay_kd` 每 200 步记录 domain dev + general dev 曲线；其他臂记录各自 dev 曲线。

## 4. 评测与判定（阈值与 #21b/#21c 完全一致）

- 门槛通过后，12 个学生 + 教师在 domain test 与 general test 全量块（129 token 窗口、stride 128）
  评测；`mean_ce(arm, split)` 为该臂 3 seeds 全部块 CE 等权平均；
- `gap_domain = mean_ce(domain_kd, general_test) − mean_ce(general_base, general_test)`；
  `gap_replay = mean_ce(replay_kd, general_test) − mean_ce(general_base, general_test)`；
  `gap_reduction = 1 − gap_replay/gap_domain`（gap_domain > 0 才有定义）；
- **benefit**：general test `replay_kd − domain_kd` 块级配对 bootstrap 2000 次 95% CI 上界 <0，
  3 seeds 均值全 <0，且 `gap_replay ≤ 0.5 × gap_domain`；
- **retention**：domain test `replay_kd − domain_base` 95% CI 上界 <0，3 seeds 均值全 <0，
  且 `Δreplay_vs_base ≤ 0.8 × ΔH1_control`；
- **verdict**：benefit 且 retention → `confirmed`；仅 benefit → `partial`；
  general 上 replay−domain_kd CI 下界 >0 → `refuted`；其余 → `not_confirmed`；
  数据不一致 → `data_mismatch`；gate 失败 → `manipulation_failed`；
- 报告 `reference`（H1 control、replay vs general_base）、所有臂 domain/general PPL、per-seed Δ/CI，
  并在文档中并列 #21b/#21c 历史数值作上下文（不纳入本实验 verdict）。

## 5. 完整可验证数据包与文件（不改 #21b/#21c）

- 不修改 `domain_replay*.py`、`domain_replay*_kernel.py`、`verify_replay.py`、
  `tests/test_step29_replay*.py` 与 #21b/#21c 结果文件；
- 新增：
  - 预注册：本文件；
  - 代码：`step29/domain_replay_late.py`、`step29/domain_replay_late_kernel.py`、
    `tests/test_step29_replay_late.py`；
  - 结果：`step29/results/domain_replay_late.json`、
    `step29/results/domain_replay_late_blocks.npz`（30 个原始 per-block CE 数组）、
    `domain_replay_late_provenance.json`、`domain_replay_late_manifest.json`、
    `domain_replay_late_teacher.json`；
  - 13 个学生/教师 checkpoint 保存到 Kaggle 输出 `domain_replay_late_out/checkpoints/`，
    不提交 git，SHA256 写入 manifest；
- 验证命令（复用现有 verifier）：
  ```bash
  .env/bin/python step29/verify_replay.py \
    --result step29/results/domain_replay_late.json \
    --blocks step29/results/domain_replay_late_blocks.npz \
    --provenance step29/results/domain_replay_late_provenance.json \
    --check-fingerprints
  ```
  必须退出码 0，测试包含归档重算。

## 6. 停止条件、预算与文档

- 单次运行；不扫其他课程安排；不追加 seeds；不改 α/T；不按 test 调参；
- 数据/下载失败、SHA mismatch、gate 失败按规则停止并归档；
- 预注册/代码/CPU 测试先提交；Kaggle 单卡 T4 单内核运行一次，预算 ≤30 分钟；
- 完成后同步：`RESEARCH_LOG.md`、`step29/README.md`、`step24/README.md`、`roadmap-matrix.md`、
  `curriculum-design.md`、`todo.md`、`大模型课程规划.md`、快速参考/FAQ/云 GPU 指南/AGENTS，
  以及 `docs/research/distillation-verifiable-data.md`；旧 #21/#21b/#21c/E2 只读保留。

## 7. 已知局限（事先声明）

- 仅测 Late-Replay 单一课程安排、单领域 IMDb、单组 α=0.5/T=2；
- 若 Late-Replay 仍未同时满足 benefit 与 retention，按预注册如实记 `partial`/`not_confirmed`，
  不包装为成功；下一步需新预注册；
- 小模型/小语料/固定 1000 步结论不外推到真实工业模型。

---

## 结果（2026-12-21，Kaggle T4，单次运行）

结果：`step29/results/domain_replay_late.json`；**verdict = partial**（benefit 通过，retention 未达 ≥80% 门槛）；训练+评测耗时 **871.4 s**（≤30 分钟）；重建数据 8 个 SHA256 与 #21 provenance 全部匹配（`data_match.all_match=true`）。

### 1. 数据、门槛与调度

- 数据 SHA 与 #21 provenance 一致；共享 tokenizer/domain/general 切分同 #21；
- 教师：9,859,968 参数，1200 步，domain dev best loss 1.4873；
- 教师门槛（domain dev，3,125 块）：`teacher − domain_base_mean` ΔCE **−0.346687**，CI **[−0.349784, −0.343527]** → 通过；
- 调度实际：900 domain batch + 100 general replay batch（phase1 1..500 全 domain；phase2 501..1000 每 5 步 replay 1 步，共 100 general）；
- 12 个学生（4 臂 × 3 seeds，508,544 参数）+ 教师在 domain/general test（3,121 / 3,136 块）评测。

### 2. Benefit（遗忘缓解，general test）

| seed | replay_kd PPL | domain_kd PPL | ΔCE（replay − domain_kd） | 95% CI |
|---|---|---|---|---|
| 42 | 8.747 | 10.980 | −0.227385 | [−0.235475, −0.218933] |
| 43 | 8.414 | 10.751 | −0.245116 | [−0.254423, −0.235581] |
| 44 | 8.707 | 11.024 | −0.235992 | [−0.245195, −0.226832] |
| **合并** | **8.621（均值）** | **10.918（均值）** | **−0.236164** | **[−0.245044, −0.227328]** |

- 3 seeds 均值全 <0、CI 上界 <0；`gap_domain = 0.401319`，`gap_replay = 0.165155`，
  `gap_reduction = 0.588470`（**58.8% ≥50%**）→ **benefit = passed**。

### 3. Retention（领域收益保留，domain test）

| seed | replay_kd PPL | domain_base PPL | ΔCE（replay − base） | 95% CI |
|---|---|---|---|---|
| 42 | 6.249 | 6.599 | −0.054495 | [−0.056425, −0.052519] |
| 43 | 6.083 | 6.380 | −0.047646 | [−0.049573, −0.045765] |
| 44 | 6.210 | 6.507 | −0.046789 | [−0.048647, −0.045011] |
| **合并** | **6.180（均值）** | **6.495（均值）** | **−0.049643** | **[−0.050977, −0.048322]** |

- 3 seeds 均值全 <0、CI 上界 <0；但 `ΔH1_control = −0.068102`，
  阈值 `Δreplay_vs_base ≤ 0.8 × ΔH1_control = −0.054482`；
  实际 `−0.049643` 保留 **72.9%** 的 H1 效应，未达 ≥80% → **retention = failed**。

### 4. 其他臂 PPL 与三档对比

| 模型 | domain test PPL | general test PPL |
|---|---|---|
| teacher | 4.616 | 8.498 |
| domain_base | 6.495 | 11.074 |
| domain_kd | **6.067** | 10.918 |
| replay_kd (late) | 6.180 | **8.621** |
| general_base | 9.644 | **7.309** |

| Replay 策略 | 通用 gap 缩小 | 领域 H1 保留 | verdict |
|---|---|---|---|
| #21b uniform 20% | 62.8% ✅ | 36.4% ❌ | partial |
| #21c uniform 10% | 42.2% ❌ | 74.3% ❌ | not_confirmed |
| **#21d late 10% total** | **58.8% ✅** | **72.9% ❌** | **partial** |

- Late-Replay 相比 uniform 20% 在相近的通用回归缓解（58.8% vs 62.8%）下大幅提高了领域保留
  （72.9% vs 36.4%），但 retention 仍低于 80% 阈值 → **verdict = `partial`**；
- 三种方案均未同时满足 benefit（≥50%）与 retention（≥80%）；继续需新预注册（如不同
  replay 损失/配比、参数隔离等），不能把本结果包装成 confirmed。

### 5. 完整可验证数据包

- `step29/results/domain_replay_late_blocks.npz`：30 个原始 per-block CE 数组，SHA256
  `d78f7b560a4a61dbd83d1e2013be70934d446c2ba4488c6c56e5bb971c2097b7`；
- `domain_replay_late_provenance.json`（data_match=true、指纹/命令/产物 SHA）、
  `domain_replay_late_manifest.json`（T4/PyTorch、13 checkpoint SHA/路径）、
  `domain_replay_late_teacher.json`；
- 校验：`step29/verify_replay.py --result step29/results/domain_replay_late.json --blocks step29/results/domain_replay_late_blocks.npz --provenance step29/results/domain_replay_late_provenance.json --check-fingerprints` → 退出 0；
- checkpoints 在 Kaggle 输出 `domain_replay_late_out/checkpoints/`（不提交 git）。
