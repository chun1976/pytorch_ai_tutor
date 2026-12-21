# 蒸馏实验可验证数据清单

> 本文件记录仓库内蒸馏相关结果的可验证程度：哪些能从原始数据复算、哪些只有聚合指标，
> 以及 #21b 起实施的“完整可验证数据包”标准。

## 1. 总览

| 实验 | 汇总结果 | 原始 per-block CE | 模型 checkpoint | 数据 SHA / 代码指纹 | 可复算 CI？ |
|---|---|---|---|---|---|
| E2 原版（作废，旧 bug） | `step29/results/distill.json` | 无 | 无 | 无 | 否 |
| E2 v1 首轮（作废，shift bug） | `e2_retest_invalid_shift.json` | 无 | 无 | 无 | 否 |
| E2 v1 复测（负结果，门槛失败） | `e2_retest.json`、`e2_retest_teacher.json` | 无 | 无 | 无 | 否 |
| E2 v2 通用蒸馏（confirmed） | `step29/results/e2_retest_v2.json` | 无（只有聚合/曲线） | 无 | `e2_retest_v2_provenance.json`（4 文件 SHA + 指纹） | 否（需重跑） |
| #21 领域蒸馏（confirmed） | `step29/results/domain_distill.json` | 无（只有聚合/曲线） | 无 | `domain_distill_provenance.json`（8 文件 SHA + 指纹） | 否（需重跑） |
| **#21b Replay（partial）** | `step29/results/domain_replay.json` | **有：`domain_replay_blocks.npz`（30 数组）** | **有：Kaggle 输出 `domain_replay_out/checkpoints/`（13 个 `.pt`，manifest 记 SHA）** | `domain_replay_provenance.json` + `domain_replay_manifest.json` | **是：`step29/verify_replay.py`** |
| **#21c Replay 10%（not_confirmed）** | `step29/results/domain_replay_10.json` | **有：`domain_replay_10_blocks.npz`（30 数组）** | **有：Kaggle 输出 `domain_replay10_out/checkpoints/`（13 个 `.pt`，manifest 记 SHA）** | `domain_replay_10_provenance.json` + `domain_replay_10_manifest.json` | **是：`step29/verify_replay.py`（传 `_10` 路径）** |
| **#21d Late-Replay（partial）** | `step29/results/domain_replay_late.json` | **有：`domain_replay_late_blocks.npz`（30 数组）** | **有：Kaggle 输出 `domain_replay_late_out/checkpoints/`（13 个 `.pt`，manifest 记 SHA）** | `domain_replay_late_provenance.json` + `domain_replay_late_manifest.json` | **是：`step29/verify_replay.py`（传 `_late` 路径）** |

> E2 v2 / #21 没有保存 per-block 原始数组与模型 checkpoint，因此只能复核已归档的汇总指标
> 与 SHA/指纹；若需从原始数组重算 CI 或复现 logits，必须重跑（属于未来独立任务，旧结果不改写）。

## 2. E2 v2（通用蒸馏，2026-12-18）

- 结果：`step29/results/e2_retest_v2.json`（gate、3139 dev/3136 test 块、3 seeds 逐 seed ΔCE/CI/PPL、
  dev 曲线、`verdict=confirmed`）
- 教师：`step29/results/e2_retest_v2_teacher.json`
- 来源：`step29/results/e2_retest_v2_provenance.json`（代码指纹与 4 个数据文件 SHA256）
- 关键数字：gate ΔCE −0.334459 CI [−0.338683, −0.330135]；test ΔCE −0.058783 CI
  [−0.060096, −0.057336]；PPL 蒸馏 6.782 vs 基线 7.192。
- 缺失：无 per-block CE 数组、无学生/教师 checkpoint 文件（无法从 JSON 重算 bootstrap CI）。

## 3. #21 领域蒸馏（2026-12-20）

- 结果：`step29/results/domain_distill.json`（gate、H1/H2 逐 seed ΔCE/CI/PPL、general 诊断、dev 曲线、
  `verdict=confirmed`）
- 教师：`step29/results/domain_distill_teacher.json`
- 来源：`step29/results/domain_distill_provenance.json`（8 个数据 SHA256 + 指纹；domain/general stats）
- 关键数字：H1 ΔCE −0.068102 CI [−0.069410, −0.066766]；H2 ΔCE −0.463423 CI
  [−0.469740, −0.457237]；general test 回归 +0.401320 CI [+0.388035, +0.414054]。
- 缺失：无 per-block CE 数组、无模型 checkpoint（同上；聚合指标可核对、CI 不可从原始块重算）。

## 4. #21b Replay 混合领域蒸馏（2026-12-20，完整可验证数据包）

- 汇总：`step29/results/domain_replay.json`（`verdict=partial`；gate/benefit/retention/reference、
  per-seed 指标、全部 PPL、dev 曲线、配置、data_match）
- 原始块：`step29/results/domain_replay_blocks.npz`（30 个数组：gate dev teacher/domain_base +
  4 臂 × 3 seeds × domain/general test + teacher 两 test；float64，368 KB 左右）
- 来源：`step29/results/domain_replay_provenance.json`（8 个数据 SHA 与 #21 provenance 全匹配、
  代码指纹、命令、blocks SHA、checkpoints SHA）
- 运行清单：`step29/results/domain_replay_manifest.json`（Python/PyTorch 2.11.0+cu130/Tesla T4、
  kernel slug、环境、13 个 checkpoint 的路径/SHA/字节数）
- 教师记录：`step29/results/domain_replay_teacher.json`
- 模型 checkpoint：`domain_replay_out/checkpoints/`（Kaggle 输出，12 个学生 + 教师；manifest 中
  有每个 SHA256；不提交 git）。拉取示例：
  ```bash
  kaggle kernels output waynechun/torch-ai-tutor-domain-replay -p /tmp/opencode/replay_ckpt \
    --file-pattern "domain_replay_out/checkpoints/.*"
  ```
- **复算命令**：
  ```bash
  .env/bin/python step29/verify_replay.py --check-fingerprints
  ```
  校验内容：由 `.npz` 重算 gate、benefit/retention ΔCE 与 95% CI、PPL、verdict，核对与 JSON
  一致；核对 `.npz` SHA256、`data_match=true` 及 10 个源码指纹；当前返回码 **0**。
- 关键结果：benefit ΔCE −0.252186 CI [−0.262355, −0.241828]，通用回归差距缩小 62.8% → passed；
  retention ΔCE −0.024789 CI [−0.026050, −0.023493]，仅保留 36.4% 的 H1 效应（阈值 ≥80%）→ failed；
  `verdict=partial`。通用 test PPL：replay 8.484 vs domain_kd 10.918 vs general_base 7.309；
  domain test PPL：replay 6.336 vs domain_base 6.495 vs domain_kd 6.067。

## 5. #21c Replay 10%（2026-12-21，完整可验证数据包）

- 汇总：`step29/results/domain_replay_10.json`（`verdict=not_confirmed`；benefit gap_reduction
  42.2% <50%，retention 74.3% <80%）；
- 原始块：`step29/results/domain_replay_10_blocks.npz`（30 个数组，SHA256
  `395351c2d947e9b00fee0880a6ff37822e1f71efe94aa9c6523f48f68f27356d`）；
- 来源/清单：`domain_replay_10_provenance.json`（data_match=true、指纹/命令/产物 SHA）、
  `domain_replay_10_manifest.json`（Python/PyTorch/T4、13 checkpoint SHA/路径）；
- 教师：`domain_replay_10_teacher.json`；
- checkpoints：Kaggle 输出 `waynechun/torch-ai-tutor-domain-replay10` 的
  `domain_replay10_out/checkpoints/`（不提交 git）；
- 校验命令：
  ```bash
  .env/bin/python step29/verify_replay.py \
    --result step29/results/domain_replay_10.json \
    --blocks step29/results/domain_replay_10_blocks.npz \
    --provenance step29/results/domain_replay_10_provenance.json \
    --check-fingerprints
  ```
  返回码 0（由 npz 重算 gate/benefit/retention/PPL/verdict 并核对 SHA/指纹）。

## 6. #21d Late-Replay 课程（2026-12-21，完整可验证数据包）

- 汇总：`step29/results/domain_replay_late.json`（`verdict=partial`；benefit gap_reduction 58.8%、
  retention 72.9% <80%）；
- 原始块：`step29/results/domain_replay_late_blocks.npz`（30 数组，SHA256
  `d78f7b560a4a61dbd83d1e2013be70934d446c2ba4488c6c56e5bb971c2097b7`）；
- 来源/清单/教师：`domain_replay_late_provenance.json`、`domain_replay_late_manifest.json`、
  `domain_replay_late_teacher.json`；data_match=true；13 checkpoint SHA/路径在 manifest；
- checkpoints 在 Kaggle 输出 `waynechun/torch-ai-tutor-domain-replay-late` 的
  `domain_replay_late_out/checkpoints/`（不提交 git）；
- 校验命令：
  ```bash
  .env/bin/python step29/verify_replay.py \
    --result step29/results/domain_replay_late.json \
    --blocks step29/results/domain_replay_late_blocks.npz \
    --provenance step29/results/domain_replay_late_provenance.json \
    --check-fingerprints
  ```
  返回码 0。

## 7. Replay 系列收口

三档 Replay（#21b uniform 20% / #21c uniform 10% / #21d late 10%）的结果、trade-off 与停止决定见
`docs/research/domain-replay-tradeoff.md`。 P0 已有 checkpoint/曲线 Pareto 分析见 `docs/research/domain-pareto-analysis.md`。三档均具备本文件定义的完整可验证数据包（blocks.npz +
provenance + manifest + verify），并均可由 `step29/verify_replay.py` 复算。

## 8. 验证原则

- 每个结论以 `step*/results/` 的 JSON 为准；数值与 CI 必须能追溯到脚本/数据 SHA/指纹；
- 只有 #21b 起具备“原始块 + checkpoint + manifest + 独立校验脚本”；
- 负结果/失败（`partial`、`manipulation_failed`、`data_mismatch`）与成功同样归档，不删除历史记录。
