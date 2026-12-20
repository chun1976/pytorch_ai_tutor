# #21b Replay 混合领域蒸馏预注册：缓解通用集回归 + 完整可验证数据包

> 在跑实验**之前**写死数据校验、4 臂对照、Replay 调度、相对阈值、verdict 与数据包标准；跑完只填结果，不改判据。
> 旧 #21 / E2 结果文件只读保留。

## 1. 背景与目标

#21 领域蒸馏在 IMDb 上 H1/H2 均 confirmed，但 general test 诊断显示通用回归：
`domain_kd` PPL 10.918 vs `general_base` 7.309，ΔCE +0.4013（95% CI [0.3880, 0.4141]）。
本实验验证：在领域 KD 训练中混入 20% 通用 WikiText 批次（Replay）能否在保留领域收益的同时
显著缩小通用集回归差距。

## 2. 数据重建与一致性校验

- 重建与 #21 完全相同的数据流程：
  - IMDb 领域：`step29/domain_corpus.py`（clean + 全局去重 + train/dev/test，seed=42）；
  - 通用 WikiText-103：`step18/build_corpus.py --source hf --hf-config wikitext-103-raw-v1
    --chars 8800000 --dev-chars 400000 --test-chars 400000 --seed 42`；
  - 共享 char tokenizer：`domain train + general train` 拼接后用 `step12/tokenizer.py --mode char
    --vocab-size 1024` 训练。
- 重建后逐文件比较 8 个 SHA256（domain/general 的 train/dev/test、tokenizer.json、
  shared_train.txt）必须与已提交的 `step29/results/domain_distill_provenance.json` 完全一致；
  任一不一致 → 停止，写 `verdict = "data_mismatch"`，不进入模型训练/评测。
- 记录 corpus stats、数据 SHA、代码指纹、repo version 与运行环境。

## 3. 同内核 4 臂（各 3 seeds）与教师门槛

由于 #21 只归档了聚合指标、没有 per-block CE 数组，本实验在**同一 T4 内核、同一数据/教师/
随机种子/预算**下重跑全部 4 个学生臂（12 个 0.51M 模型）与领域教师：

- 学生统一配置：`distill.build_student`（约 0.51M：d128 / 2 层 / GQA / ffn 352）；
  1000 步、batch 8、seq 128、lr 3e-4、AdamW、clip 1.0；seeds **42, 43, 44**；
- 四臂：
  1. `domain_base`：`domain train` 纯 CE；
  2. `domain_kd`：`domain train` 上领域教师 KD，`α=0.5, T=2`，逐 token 平均 KL + 修正 shift/BOS/EOS；
  3. `replay_kd`：Replay 混合训练（见第 4 节）；
  4. `general_base`：`general train` 纯 CE；
- 教师：与 #21 相同，`small`（约 9.86M）在 `domain train` 1200 步（batch 16/seq 256/lr 3e-4/
  seed 42），`domain dev` 选 `best.pt`；
- **有效教师门槛（domain dev）**：教师 CE vs 3 个 `domain_base` 的平均 CE，块级配对 bootstrap
  2000 次；`mean<0 且 CI 上界<0` 才通过；失败写 `verdict="manipulation_failed"` 并停止，不读
  `test`；`test` 只在门槛通过后读取评测。

## 4. Replay 调度与损失

- 固定 5-step 循环：1000 步中 `step % 5 == 0` 为 Replay 通用 batch（共 200 步 = 20%），
  其余 800 步为 domain batch（80%）；
- 两条独立确定性 RNG 流：
  - `domain_rng = random.Random(seed)`：为非 replay 步采样 domain batch；
  - `general_rng = random.Random(seed + 10000)`：为 replay 步采样 general batch；
- 每个 batch 尺寸仍为 8 × 129（8 序列，seq 128 + 1 目标位），不改变 batch size；
- **损失语义**：
  - domain batch：`loss = 0.5 * CE + 0.5 * T^2 * token_mean_KL(student/T || domain_teacher/T)`，
    `T=2`（与 #21 的 `domain_kd` 相同）；
  - general replay batch：**只用纯 CE**（`loss = CE`），不蒸领域教师的 general logits
    （依据 #21 事实：领域教师在 general test PPL 8.498 弱于 general_base 生 7.309）；
  - 所有臂 AdamW、lr 3e-4、clip 1.0 一致；教师 `eval()` + `no_grad()`。
- `replay_kd` 每 200 步同时记录 **domain dev 与 general dev** CE 曲线；`domain_base` 记录
  domain dev、`general_base` 记录 general dev；`domain_kd` 记录 domain dev（曲线仅诊断）。

## 5. 评测与判定

- 门槛通过后，12 个学生 + 教师在 **domain test 与 general test** 全量块（129 token 窗口、
  stride 128）上评测；块级 CE 向量全部保存。
- `mean_ce(arm, split)` = 该臂 3 seeds 全部块 CE 的等权平均；PPL = `exp(mean_ce)`（仅报告）。
- 定义：
  - `gap_domain = mean_ce(domain_kd, general_test) − mean_ce(general_base, general_test)`
  - `gap_replay = mean_ce(replay_kd, general_test) − mean_ce(general_base, general_test)`
  - `gap_reduction = 1 − gap_replay / gap_domain`（`gap_domain > 0` 才有定义）
- **benefit（遗忘缓解）**：
  - general test 上 `Δ_benefit = CE(replay_kd) − CE(domain_kd)` 块级配对 bootstrap 2000 次，
    95% CI 上界 < 0，且 3 个 seed 均值全 < 0；
  - 且 `gap_domain > 0`、`gap_replay <= 0.5 * gap_domain`（回归差距缩小 ≥50%）。
- **retention（领域保留）**：
  - domain test 上 `Δ_retention = mean_ce(replay_kd) − mean_ce(domain_base)` 的块级配对
    bootstrap 95% CI 上界 < 0，且 3 个 seed 均值全 < 0；
  - 且 `Δ_retention <= 0.8 * ΔH1_control`，其中
    `ΔH1_control = mean_ce(domain_kd) − mean_ce(domain_base)`（负值；要求保留 ≥80% 效应幅度）；
- **verdict 优先级**：
  - 数据 SHA 不一致 → `data_mismatch`；
  - gate 失败 → `manipulation_failed`；
  - benefit 且 retention → `confirmed`；
  - benefit 且非 retention → `partial`；
  - general test 上 `replay_kd − domain_kd` 的 95% CI 下界 > 0（replay 显著更差）→ `refuted`；
  - 其余 → `not_confirmed`。
- 另报告 `reference`：H1_control（domain_kd vs domain_base）、H2_replay（replay_kd vs
  general_base）完整 per-seed 指标、所有臂 domain/general test PPL/ΔCE/CI。

## 6. 完整可验证数据包（本次起强制）

- `step29/results/domain_replay.json`：汇总结果（gate、benefit、retention、reference、verdict、
  per-seed 指标、曲线、配置、数据一致性、provenance）；
- `step29/results/domain_replay_blocks.npz`：**原始 per-block CE 数组**（gate dev 全臂/教师 +
  12 个学生与教师在 domain/general test 的全部块），SHA256 写入 provenance；
- `step29/results/domain_replay_provenance.json` & `domain_replay_manifest.json`：
  数据 stats/SHA、代码指纹、git version、命令、环境（Python/PyTorch/CUDA/GPU）、全部产物 SHA256；
- `step29/results/domain_replay_teacher.json`：教师训练曲线/配置；
- **checkpoints**：12 个学生与教师 checkpoint 保存到 Kaggle 输出
  `domain_replay_out/checkpoints/`，每个文件 SHA256 写入 manifest；大文件不提交 git，
  提供 `kaggle kernels output` 拉取方式；
- 新增 `step29/verify_replay.py`：从 `.npz` 重算 gate、PPL、benefit/retention、verdict 并核对
  result JSON 与 SHA256（退出码 0/1）；配套测试 `tests/test_step29_replay.py`；
- 新增 `docs/research/distillation-verifiable-data.md`：盘点 E2 v2/#21 的既有可验证数据，
  明确标注旧实验未保存 per-block 数组与 checkpoint（仅聚合结果，不能从 JSON 重算原始 CI）。

## 7. 停止条件、产物与预算

- 单次运行；不追加 seeds、不改 replay 比例 20%、不改 α/T、不按 test 结果调参；
- 数据/下载失败、SHA mismatch、门槛失败按第 2/3 节停止并归档（不写伪结果）；
- 新增 `step29/domain_replay.py`、`step29/domain_replay_kernel.py`、`step29/verify_replay.py`、
  `tests/test_step29_replay.py`；预注册先提交，代码/CPU 测试通过后 Kaggle 单卡 T4 单内核
  运行一次，训练预算 ≤30 分钟；
- 结果归档并同步：`RESEARCH_LOG.md`、`GLOSSARY.md`（replay / 可验证数据包）、`step29/README.md`、
  `step24/README.md`、`roadmap-matrix.md`、`curriculum-design.md`、`todo.md`、进度看板、快速参考、
  FAQ、云 GPU 指南、AGENTS，并跑全量 pytest；旧 #21/E2 数据只读保留。

## 8. 已知局限（事先声明）

- 仅测 80/20 单比例、单领域 IMDb、单组 KD 超参 α=0.5/T=2；不扫比例/温度；
- Replay 能缓解的遗忘有限，不应解读为“恢复全部通用能力”；
- 小模型/小语料/固定 1000 步结论不外推到真实工业模型；
- 数据 SHA 校验要求 Kaggle 环境重建 `datasets` 输出与 #21 完全一致；若 HF 版本变化导致
  字节不一致，按 `data_mismatch` 失败而非改口径。

---

## 结果（2026-12-20，Kaggle T4，单次运行）

结果：`step29/results/domain_replay.json`；**verdict = partial**（benefit 通过，retention 未达 ≥80% 门槛）。训练+评测耗时 **833.5 s**（≤30 分钟）；数据重建 8 个 SHA256 与 #21 provenance **全部匹配**（`data_match.all_match=true`）。

### 1. 数据、教师门槛与预算

- 重建 IMDb/WikiText-103/共享 tokenizer 的 8 个 SHA256 与 #21 provenance 全部一致；
  domain train/dev/test = 8,799,277 / 399,815 / 399,195 字符；general train = 8,799,753 字符；
- 教师：9,859,968 参数，1,200 步，domain dev best loss 1.4873；
- 有效教师门槛（domain dev，3,125 块）：`teacher − domain_base_mean` ΔCE **−0.346687**，
  CI **[−0.349784, −0.343527]** → 通过；
- 学生：12 个 508,544 参数模型（4 臂 × 3 seeds），1000 步 / batch 8 / seq 128；
  replay 调度实际为 800 domain batch + 200 general batch（20%）。

### 2. Benefit（遗忘缓解，general test，3,136 块）

| seed | replay_kd PPL | domain_kd PPL | ΔCE（replay − domain_kd） | 95% CI |
|---|---|---|---|---|
| 42 | 8.650 | 10.980 | −0.238501 | [−0.248057, −0.228731] |
| 43 | 8.334 | 10.751 | −0.254729 | [−0.265083, −0.244081] |
| 44 | 8.472 | 11.024 | −0.263327 | [−0.274338, −0.252233] |
| **合并** | **8.484（均值）** | **10.918（均值）** | **−0.252186** | **[−0.262355, −0.241828]** |

- 3 seeds 均值全 <0，CI 上界 <0；`gap_domain = 0.401319`，`gap_replay = 0.149134`，
  `gap_reduction = 0.628391`（**回归差距缩小 62.8% ≥50%**）；
- **benefit = passed**。general_base PPL 7.309、teacher 8.498（复习：replay 把 domain_kd 的
  10.918 拉回 8.484，但尚未回到 general_base 的 7.309）。

### 3. Retention（领域收益保留，domain test，3,121 块）

| seed | replay_kd PPL | domain_base PPL | ΔCE（replay − base） | 95% CI |
|---|---|---|---|---|
| 42 | 6.445 | 6.599 | −0.023524 | [−0.025443, −0.021540] |
| 43 | 6.176 | 6.380 | −0.032382 | [−0.034240, −0.030442] |
| 44 | 6.388 | 6.507 | −0.018460 | [−0.020285, −0.016620] |
| **合并** | **6.336（均值）** | **6.495（均值）** | **−0.024789** | **[−0.026050, −0.023493]** |

- 3 seeds 均值全 <0、CI 上界 <0；但 `ΔH1_control = −0.068102`，
  预注册门槛 `Δreplay_vs_base ≤ 0.8 × ΔH1_control = −0.054482`；
  实际 `−0.024789` 只保留 **36.4%** 的 H1 效应幅度（`0.024789/0.068102 ≈ 0.364`），
  未达到 ≥80% → **retention = failed**。

### 4. 其他臂 PPL 与参考

| 模型 | domain test PPL | general test PPL |
|---|---|---|
| teacher | 4.616 | 8.498 |
| domain_base | 6.495 | 11.074 |
| domain_kd | **6.067** | 10.918 |
| replay_kd | 6.336 | **8.484** |
| general_base | 9.644 | **7.309** |

（reference：`domain_kd vs domain_base` domain test H1 control ΔCE −0.068102；replay_kd vs
general_base domain test 见 JSON `reference.h2_replay_vs_general_base`。）

### 5. 判定与解释

- 预注册判定：benefit 通过但 retention 未达 ≥80% → **verdict = `partial`**（不写成 confirmed）；
- 工程含义：20% CE replay 以明显减小领域收益为代价，把通用回归差距缩小 62.8%；
  这验证了“replay 能缓解遗忘”，但也说明当前 80/20 配比并未同时满足预注册的
  “保留 ≥80% 领域收益”目标；
- 若继续研究，下一步应作为新预注册实验测试更小 replay 比例/回放课程，不能把本结果包装成 confirmed。

### 6. 完整可验证数据包（已归档）

- `step29/results/domain_replay.json`：上述全部汇总与 per-seed 结果；
- `step29/results/domain_replay_blocks.npz`：**30 个原始 per-block CE 数组**（gate dev + 12 学生与教师在
  domain/general test），SHA256 `a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855`；
- `step29/results/domain_replay_provenance.json`：8 个数据 SHA 与 `data_match=true`、代码指纹、命令与产物 SHA；
- `step29/results/domain_replay_manifest.json`：Python/PyTorch 2.11.0+cu130/Tesla T4、13 个 checkpoint
  （12 学生 + 教师）的 SHA256 与路径；
- `step29/results/domain_replay_teacher.json`：教师训练记录；
- 校验：`.env/bin/python step29/verify_replay.py --check-fingerprints` 退出码 0（gate/benefit/retention/PPL
  全部由 `.npz` 重算且 SHA/指纹一致）；
- Checkpoints 位于 Kaggle 输出 `domain_replay_out/checkpoints/`，不在 git 中，manifest 已记录 SHA256。
