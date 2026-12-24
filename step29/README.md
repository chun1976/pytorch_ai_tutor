# Step 29：Capstone II —— 可累积、可回滚

**与 Step 23 的区别**：23 证明"链路能跑"，29 证明"系统会变好，且能回滚"。

## 阶段

```
prepare（种子记忆 + 技能门禁）→ train（SFT 或蒸馏）→ eval（四臂 × 40 题）→ report
```

```bash
cd step29
python capstone2_pipeline.py --config configs/tiny.yaml --skip-train   # CPU，约 1 秒
python capstone2_pipeline.py --config configs/cloud.yaml               # GPU（Kaggle）
```

`--only/--force` 与 `state.json` 支持续跑；`--skip-train` 复用已有 checkpoint。

## 40 个留出任务

| 组 | 数量 | 只有什么能答 |
|---|---|---|
| memory | 10 | 结构化记忆（事实检索） |
| skill | 10 | 知识对象（3 步算术链） |
| both | 20 | 记忆提供参数 + 技能执行 |

## 四臂消融（CPU 实测）

| 臂 | 完成率 | memory | skill | both | 调用/任务 |
|---|---|---|---|---|---|
| baseline（无记忆无技能） | 0.000 | 0.00 | 0.00 | 0.00 | 1.75 |
| memory only | 0.250 | **1.00** | 0.00 | 0.00 | 2.25 |
| skills only | 0.750 | 0.00 | **1.00** | 1.00 | 1.00 |
| **both** | **0.975** | 1.00 | 1.00 | 0.95 | **1.52** |

归因清晰：记忆只影响 memory/both 组，技能只影响 skill/both 组。

## 四条验收（全部通过）

| 判据 | 结果 |
|---|---|
| 完成率提升 CI 下界 > 0 | +0.975，CI [0.925, 1.000] ✅ |
| 成本不劣化 >20% | 调用差值 −0.225，CI [−0.375, −0.075] ✅ |
| 一进一拒 | `chain_three` 5/5 通过；`chain_three_wrong` 0/5 被拒 ✅ |
| 回滚回到基线 | 回滚后 0.000，差值 CI [0, 0] ✅ |

## 局限（必须一起读）

- 任务是**脚本构造**的，"提升 0.975"由构造决定，不是真实分布上的效应；
- Agent 是**规则版**，训练出的 LM 只作为 pipeline 产物，不在评测路径上；
- 技能门禁只验证 5 个样本，门槛低；
- `--skip-train` 下训练阶段为空，报告中会标注 `skipped`。

## E2 蒸馏（并入 train 阶段）

### 原始结果（CPU 实测，2026-12-14）

| 项 | 值 |
|---|---|
| 教师 / 学生参数 | 3.1M / **0.51M** |
| 蒸馏（α=0.5, T=2）PPL | 154.5 |
| 基线（同学生、同步数、纯 CE）PPL | **101.2** |
| CE 差（旧实现） | 蒸馏显著更差（CI 不含 0） |
| 判定 | **refuted** |

> 复盘发现该实现有两处 bug：KL 用 `batchmean` 在 `(B,T,V)` 上放大了 T 倍；
> 且 `GPT.forward` 内部已 shift，训练/评估又传了已 shift 的 labels 造成双重 shift。
> 原始结果保留在 `results/distill.json`，仅在复测与文档中作为历史记录。

### E2 复测（预注册 `docs/research/E2-retest.md`，Kaggle T4，2026-12-17）

修正：KL 逐 token 平均、labels 只 shift 一次、文档加 `<bos>/<eos>`、教师取验证最优。

| 项 | 值 |
|---|---|
| 教师 / 学生参数 | 9.87M（`small`）/ 0.51M |
| 学生预算 | 1000 步（batch 8，seq 128），T4 26.4 s |
| 验证块 | 96 块 × 128 token |
| 教师 PPL | 52.925（训练日志最佳 val PPL 38.85） |
| 蒸馏 PPL | 31.246 |
| 纯 CE 基线 PPL | **28.455** |
| CE 差（蒸馏−基线） | **+0.0936**，95% CI [+0.0751, +0.1122] |
| 判定 | **refuted**（蒸馏仍显著更差；教师验证集上不更强，操纵检查失败） |

教师在 20 万字符重复语料上过拟合（train loss 0.041，val 在 step 300 最优后回升），
同一验证块上 PPL 52.9 高于学生基线 28.5，因此本次测试**不能**回答"真正更强教师是否有用"。
首轮因双重 shift bug 作废的结果见 `results/e2_retest_invalid_shift.json`；
证据：`results/e2_retest.json`、`results/e2_retest_teacher.json`。

### E2 复测 v2（预注册 `docs/research/E2-retest-2.md`，Kaggle T4，2026-12-18）

不重复 WikiText-103 三方切分（train 8.80M / dev 0.40M / test 0.40M chars，overlap=0）+
有效教师门槛 + 3 seeds（42/43/44）+ 全量块配对 bootstrap。

| 项 | 值 |
|---|---|
| 教师 / 学生参数 | 9.86M（`small`，1200 步，dev best loss 1.5668）/ 0.51M |
| `dev` 门槛（3139 块） | teacher−baseline_mean CE **−0.3345**，CI **[−0.3387, −0.3301]** → 通过 |
| 学生预算 | 1000 步/seed（batch 8，seq 128），3 seeds，T4 总耗时 **721.9 s** |
| `test`（3136 块） | 蒸馏 PPL **6.782** vs 基线 **7.192**（teacher 5.129） |
| 合并 CE 差（蒸馏−基线） | **−0.058783**，95% CI **[−0.060096, −0.057336]** |
| 每 seed 差值 | 42: −0.0565；43: −0.0530；44: −0.0668（全部 CI 上界 < 0） |
| 判定 | **confirmed**（3 个 seed 都优于基线） |

证据：`results/e2_retest_v2.json`、`results/e2_retest_v2_teacher.json`、
`results/e2_retest_v2_provenance.json`；旧负结果文件保留不改写。

## GPU 实测（Kaggle T4，2026-12-14）

| 项 | 值 |
|---|---|
| 预训练（100 步，tiny） | 末段 **44,597 tok/s**；val_loss 6.54 → **4.07** |
| SFT（300 步） | **11.4 秒** |
| 四臂（GPU） | baseline 0.000 / memory 0.250 / skills 0.750 / both **0.975** |
| 四条验收 | 全部通过（与 CPU 一致） |
| 代码指纹 | `arms.py ab9035969c`、`memory_store.py bcab437389`（与 HEAD 一致） |
| 产物 | `memory/ skills/ train/ results/ report.md` 均已归档 |

**读法**：GPU 与 CPU 的评测数字一致，说明 Step 29 的验收不依赖设备；
训练阶段只在 GPU 上补了吞吐与耗时，不改变四臂结论。

## Kaggle 运行

```bash
KERNEL_SRC=$PWD/step29/kaggle_kernel.py KERNEL_SLUG=torch-ai-tutor-capstone2 \
  NO_WAIT=1 SKIP_DATASET=1 bash step23/kaggle/push.sh
```

kernel 会先补 tokenizer，再用 `configs/cloud.yaml` 跑完整四阶段。

## #21 领域蒸馏（2026-12-20，Kaggle T4）

预注册见 `docs/research/domain-distillation.md`。IMDb 影评（train 8.80M / dev 400k / test 400k 字符）
+ WikiText-103 通用（同预算），共享 char tokenizer；领域教师 `small` 9.86M 先通过 domain dev
有效教师门槛。

| 项 | 值 |
|---|---|
| 有效教师门槛（3,125 块） | teacher−domain_base_mean ΔCE **−0.3467**，CI **[−0.3498, −0.3435]** → 通过 |
| H1（domain_kd vs domain_base，3,121 块） | PPL **6.067 vs 6.495**；ΔCE **−0.0681**，CI **[−0.0694, −0.0668]**；3 seeds 全 <0 → **confirmed** |
| H2（domain_kd vs general_base） | PPL **6.067 vs 9.644**；ΔCE **−0.4634**，CI **[−0.4697, −0.4572]**；3 seeds 全 <0 → **confirmed** |
| 顶层 verdict | **confirmed**（gate 通过 + H1/H2 confirmed） |
| 通用 test 诊断（3,136 块） | general_base PPL 7.309、domain_kd 10.918；`domain_kd − general_base` ΔCE **+0.4013**，CI [0.3880, 0.4141]（trade-off 如实报告） |
| 运行 | T4 单内核 822.1 s；指纹/数据 SHA256 见 provenance；旧 E1/E2 结果未改写 |

代码：`domain_corpus.py`、`domain_distill.py`、`domain_distill_kernel.py`；结果：
`results/domain_distill.json`、`domain_distill_teacher.json`、`domain_distill_provenance.json`；
测试：`tests/test_step29_domain.py`（5 项）。

## #21b Replay 混合领域蒸馏（2026-12-20，Kaggle T4，完整可验证数据包）

预注册见 `docs/research/domain-distillation-replay.md`。同内核 4 臂（domain_base / domain_kd /
replay_kd / general_base）× 3 seeds + 领域教师；数据 8 个 SHA256 与 #21 provenance 全部匹配。

| 项 | 值 |
|---|---|
| 有效教师门槛（3,125 块） | ΔCE **−0.3467**，CI **[−0.3498, −0.3435]** → 通过 |
| Benefit（general test） | `replay_kd − domain_kd` ΔCE **−0.2522**，CI **[−0.2624, −0.2418]**，3 seeds 全 <0；gap_domain 0.4013 → gap_replay 0.1491，回归差距缩小 **62.8%** → passed |
| Retention（domain test） | `replay_kd − domain_base` ΔCE **−0.0248**，CI **[−0.0261, −0.0235]**，3 seeds 全 <0；但仅保留 **36.4%** H1 效应（预注册要求 ≥80%）→ failed |
| 顶层 verdict | **partial**（遗忘缓解通过；领域收益保留未达标） |
| PPL（domain / general test） | replay_kd **6.336 / 8.484**；domain_kd 6.067 / 10.918；domain_base 6.495 / 11.074；general_base 9.644 / 7.309 |

完整可验证数据包：
- `results/domain_replay.json`、`domain_replay_blocks.npz`（30 个原始 per-block CE 数组，SHA256 `a17e4299…`）、
  `domain_replay_provenance.json`、`domain_replay_manifest.json`、`domain_replay_teacher.json`；
- 校验命令 `.env/bin/python step29/verify_replay.py --check-fingerprints` → 退出码 0；
- checkpoints 位于 Kaggle 输出 `domain_replay_out/checkpoints/`（13 个 `.pt`，SHA256 在 manifest），
  不提交 git；旧 #21/E2 数据可验证程度见 `docs/research/distillation-verifiable-data.md`。
- 测试：`tests/test_step29_replay.py`（7 项，含归档数据重算）。

## #21c Replay 10% 混合领域蒸馏（2026-12-21，Kaggle T4，完整可验证数据包）

预注册见 `docs/research/domain-distillation-replay-10.md`。与 #21b 唯一差异：Replay 比例 10%
（900 domain + 100 general batch，10-step 循环）；数据 8 SHA 与 #21 provenance 全匹配，教师门槛通过。

| 项 | 值 |
|---|---|
| Benefit（general test） | `replay_kd − domain_kd` ΔCE **−0.1695**，CI **[−0.1774, −0.1618]**，3 seeds 全 <0；gap 0.4013 → 0.2318，缩小 **42.2%**（要求 ≥50%）→ failed |
| Retention（domain test） | `replay_kd − domain_base` ΔCE **−0.0506**，CI **[−0.0519, −0.0492]**，3 seeds 全 <0；保留 **74.3%** H1（要求 ≥80%）→ failed |
| 顶层 verdict | **not_confirmed** |
| PPL（domain / general test） | replay_kd **6.174 / 9.216**；domain_kd 6.067 / 10.918；domain_base 6.495 / 11.074；general_base 9.644 / 7.309 |

对比 #21b（20%）：10% 提高领域保留（36.4%→74.3%）但通用回归缓解下降（62.8%→42.2%）；
两档均未同时满足两项阈值。完整可验证数据包：`results/domain_replay_10.json`、
`domain_replay_10_blocks.npz`（SHA256 `395351c2…`）、`domain_replay_10_provenance.json`、
`domain_replay_10_manifest.json`、`domain_replay_10_teacher.json`；验证：
`.env/bin/python step29/verify_replay.py --result step29/results/domain_replay_10.json --blocks step29/results/domain_replay_10_blocks.npz --provenance step29/results/domain_replay_10_provenance.json --check-fingerprints` → 退出 0；
checkpoints 在 Kaggle 输出 `domain_replay10_out/checkpoints/`（13 个，SHA 在 manifest）。

## #21d Late-Replay 课程（2026-12-21，Kaggle T4，完整可验证数据包）

预注册见 `docs/research/domain-distillation-replay-late.md`。前 500 步纯 domain KD，后 500 步按
20% replay（总 100 general / 900 domain = 10% 总预算）；数据 8 SHA 与 #21 全匹配，教师门槛通过。

| 项 | 值 |
|---|---|
| Benefit（general test） | `replay_kd − domain_kd` ΔCE **−0.2362**，CI **[−0.2450, −0.2273]**，3 seeds 全 <0；gap 0.4013 → 0.1652，缩小 **58.8%**（≥50%）→ passed |
| Retention（domain test） | `replay_kd − domain_base` ΔCE **−0.0496**，CI **[−0.0510, −0.0483]**，3 seeds 全 <0；保留 **72.9%** H1（<80%）→ failed |
| 顶层 verdict | **partial** |
| PPL（domain / general test） | replay_kd **6.180 / 8.621**；domain_kd 6.067 / 10.918；domain_base 6.495 / 11.074；general_base 9.644 / 7.309 |

三档对比：uniform 20%（62.8% / 36.4%，partial）、uniform 10%（42.2% / 74.3%，not_confirmed）、
late 10% total（58.8% / 72.9%，partial）——均未同时达到 benefit≥50% 且 retention≥80%。
完整可验证数据包：`results/domain_replay_late.json`、`domain_replay_late_blocks.npz`（SHA256 `d78f7b56…`）、
`domain_replay_late_provenance.json`、`domain_replay_late_manifest.json`、`domain_replay_late_teacher.json`；
`verify_replay.py` 传 `domain_replay_late_*` 路径 + `--check-fingerprints` 退出 0；checkpoints 在 Kaggle 输出
`domain_replay_late_out/checkpoints/`（13 个，SHA 在 manifest）。

## Replay 系列收口（2026-12-21）

三档 Replay 均未同时满足预注册的 benefit（gap 缩小 ≥50%）与 retention（H1 保留 ≥80%）：

| 策略 | gap 缩小 | H1 保留 | verdict |
|---|---|---|---|
| Uniform 20%（#21b） | 62.8% | 36.4% | partial |
| Uniform 10%（#21c） | 42.2% | 74.3% | not_confirmed |
| Late-Replay 10% total（#21d） | 58.8% | 72.9% | partial |

该线**已收口，停止运行 GPU**；总结与后续候选机制见 `docs/research/domain-replay-tradeoff.md`。

P0 已有 checkpoint/曲线 Pareto 分析（2026-12-21）：三档各 13 个 checkpoint 仅存最终 step1000，
45/45 条 dev 曲线单调不增，未发现已有更优 checkpoint；见 `docs/research/domain-pareto-analysis.md`。

#22 参数隔离领域适配（2026-12-21，T4，`domain_adapt22.py` / `domain_adapt22_kernel.py`）：冻结 #21b
general_base（seed 42/43/44）+ 领域 LoRA（W_q/W_k/W_v，r=4/α=8/dropout=0.1），基座完全冻结；
P1（seed42 门禁）→ P2（r2/a4、r8/a16 仅诊断）→ P3（3 seeds）→ P4（重算校验）全部完成。

| 指标 | 结果 |
|---|---|
| 操纵检查 | drift=0；ON/OFF 开关；OFF==基座 logits 差 0.0；OFF vs #21b general_base 块最大差 0.0；5,120/513,664 trainable |
| Benefit | **passed**：general `adapter_ON − domain_kd` ΔCE −0.233988 CI [−0.245108,−0.222385]；gap_adapter 0.167331 CI [0.164591,0.170009]；gap_domain 0.401319；Benefit **58.3%** |
| Retention | **failed**：domain `adapter_ON − domain_base` ΔCE +0.326603 CI [0.321835,0.331381]；ΔH1 −0.068102；ratio −4.796（方向相反） |
| Interference_general | +0.167331 CI [0.164591,0.170009] → **positive_interference**（general PPL OFF 7.309 → ON 8.640） |
| Domain effect | −0.068718 CI [−0.070732,−0.066701]（domain PPL OFF 9.644 → ON 9.003） |
| P2 诊断（seed42） | r2/a4：Benefit 63.8%，Retention Δ +0.3571；r8/a16：Benefit 54.7%，Retention Δ +0.3091；均不改主配置/verdict |
| 顶层 verdict | **`partial`**（Benefit 通过，Retention 未通过；不追加 seeds/调参） |

数据包：`step29/results/domain_adapt22.json`、`domain_adapt22_blocks.npz`、`domain_adapt22_provenance.json`、
`domain_adapt22_manifest.json`、`domain_adapt22_p1*`、`domain_adapt22_p2_*`、`domain_adapt22_p4_verification.json`
（checkpoints 留存 Kaggle 输出，SHA 在 manifest/provenance）。验证：
`.env/bin/python step29/verify_domain_adaptation22.py --check-fingerprints`（`ok=true`）。
文档：`docs/research/domain-adaptation-22-results.md`、`-preregistration.md`、`-metrics.md`、`-experiment-matrix.md`、
`-data-contract.md`、`-implementation-review.md`。

# P0-followup：Replay 中间 checkpoint Test Pareto（2026-12-25 FROZEN + Gate 3 通过；未跑 GPU）：
`domain_replay_p0.py`、`verify_p0_intermediate.py`、`domain_replay_p0_kernel.py`、`tests/test_step29_p0_intermediate.py`；
协议与审查见 `docs/research/p0-intermediate-checkpoint-preregistration.md`、`-implementation-review.md`。

P0-followup T4 结果（2026-12-25，kernel v1）：**verdict `not_confirmed`**；三档配置所有中间 checkpoint
（200/400/600/800）在 domain/general 两轴均差于最终 step1000；最终点复现 `max_abs_diff=1.05e-5`；
结果 `step29/results/p0_intermediate*`（90 块数组/45 ckpt SHA/P4 verify ok），见 `docs/research/p0-intermediate-checkpoint-results.md`。