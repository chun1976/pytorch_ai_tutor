# #21 Replay 系列收口：三档策略的通用回归 vs 领域保留 trade-off

> 状态：**已收口（停止该线，不再运行 GPU）**。  
> 本文件只总结 #21b/#21c/#21d 已完成实验，不改变任何预注册判据或旧结果文件。

## 1. 问题与固定判据

在 #21 领域蒸馏（IMDb + WikiText-103，共享 char tokenizer，有效教师门槛通过，H1/H2 confirmed）发现
通用 test 回归 +0.4013 CE 后，连续测试了三档 Replay 策略（阈值三档完全一致）：

- **benefit（遗忘缓解）**：general test `replay_kd − domain_kd` 的块级配对 bootstrap 95% CI 上界 <0，
  3 seeds 均值全 <0，且 `gap_reduction ≥ 50%`（`gap = mean_ce(arm) − mean_ce(general_base)`）；
- **retention（领域保留）**：domain test `replay_kd − domain_base` 的 95% CI 上界 <0，
  3 seeds 均值全 <0，且保留 `≥80%` 的 H1 对照效应（`ΔH1_control = −0.068102`）；
- 两者都过才 `confirmed`；仅 benefit 过为 `partial`；两项都不过且方向正确为 `not_confirmed`。

## 2. 三档结果总表

| 实验 | Replay 策略 | Benefit：gap 缩小 | Retention：H1 保留 | Verdict |
|---|---|---|---|---|
| #21b | Uniform 20%（每 5 步 1 次 general，200 个 general batch） | **62.8%** ✅ | 36.4% ❌ | **partial** |
| #21c | Uniform 10%（每 10 步 1 次 general，100 个 general batch） | 42.2% ❌ | 74.3% ❌ | **not_confirmed** |
| #21d | Late-Replay：前 500 步纯 domain，后 500 步 20% replay（总 100 general batch） | **58.8%** ✅ | 72.9% ❌ | **partial** |

### 关键数字

- **#21b Uniform 20%**
  - benefit ΔCE **−0.2522**，CI [−0.2624, −0.2418]；gap 0.4013 → 0.1491（缩小 62.8%）
  - retention ΔCE **−0.0248**，CI [−0.0261, −0.0235]；保留 36.4% H1
  - general test PPL：replay 8.484 / domain_kd 10.918 / general_base 7.309
- **#21c Uniform 10%**
  - benefit ΔCE **−0.1695**，CI [−0.1774, −0.1618]；gap 0.4013 → 0.2318（缩小 42.2%）
  - retention ΔCE **−0.0506**，CI [−0.0519, −0.0492]；保留 74.3% H1
  - general test PPL：replay 9.216 / domain_kd 10.918 / general_base 7.309
- **#21d Late-Replay 10% total**
  - benefit ΔCE **−0.2362**，CI [−0.2450, −0.2273]；gap 0.4013 → 0.1652（缩小 58.8%）
  - retention ΔCE **−0.0496**，CI [−0.0510, −0.0483]；保留 72.9% H1
  - general test PPL：replay 8.621 / domain_kd 10.918 / general_base 7.309

（三档均：数据 8 个 SHA256 与 #21 provenance 全匹配；教师门槛通过 ΔCE −0.346687 CI
[−0.349784, −0.343527]；T4 单内核，分别 833.5 s / 848.8 s / 871.4 s。）

## 3. 结论（收口）

1. **没有一档同时满足预注册的 benefit（≥50%）与 retention（≥80%）**：
   - Uniform 20% 最擅长缓解遗忘，但领域 H1 只剩 36.4%；
   - Uniform 10% 保留领域最多（74.3%），但遗忘缓解不足（42.2%）；
   - Late-Replay 把 20% 的遗忘缓解（58.8%）与接近 10% 的领域保留（72.9%）结合起来，
     是当前 Pareto 上最均衡的点，但仍差 retention 阈值 7.1pp。
2. **静态比例或简单时间重排无法同时过两阈值**：在已测三档中停止调比例/调度，不再追加 GPU；
   该线收口为 trade-off 曲线与负结果，不写成成功。
3. **P0 检查（2026-12-21）**：已有最终 checkpoint 与 45/45 条 dev 曲线分析见
   `docs/research/domain-pareto-analysis.md`；未发现已有更优 checkpoint，中间权重未保存。
4. **#22 后续**：参数隔离领域适配协议（FROZEN 2026-12-21）T4 结果 **partial**（Benefit 58.3% 通过，Retention 失败，positive interference），见 `docs/research/domain-adaptation-22-results.md`；仍未同时满足两阈值。
5. **如未来继续**，必须另立新预注册并改变机制而非继续调 replay 比例，候选：
   - 双教师 KD（domain teacher 监督 domain batch + general teacher 监督 general replay batch）；
   - 参数隔离/LoRA 风格领域适配器（从结构上减少遗忘）；
   - 中间 checkpoint/曲线 Pareto 分析（当前只评测最终 checkpoint）。
   这些均**未实施**，不在本次收口范围内。

## 4. 证据与完整可验证数据包

| 实验 | 汇总/预注册 | 原始块（SHA256） | 校验命令 |
|---|---|---|---|
| #21b | `docs/research/domain-distillation-replay.md`、`step29/results/domain_replay.json` | `domain_replay_blocks.npz`（`a17e4299…`） | `verify_replay.py --result ... --blocks ... --provenance ...` |
| #21c | `docs/research/domain-distillation-replay-10.md`、`step29/results/domain_replay_10.json` | `domain_replay_10_blocks.npz`（`395351c2…`） | 同上（传 `_10` 路径） |
| #21d | `docs/research/domain-distillation-replay-late.md`、`step29/results/domain_replay_late.json` | `domain_replay_late_blocks.npz`（`d78f7b56…`） | 同上（传 `_late` 路径） |

- 三档均带 provenance（数据/代码/产物 SHA、命令）、manifest（T4/PyTorch 环境、13 checkpoint SHA/路径）、
  teacher 训练记录；checkpoints 在各自 Kaggle 输出目录（不提交 git）；
- 完整清单与限制见 `docs/research/distillation-verifiable-data.md`；
- 预注册与结果文件、旧 #21/E2 文件均保持只读。

## 5. 边界

- 结论仅限 IMDb 领域、char-level 0.51M 学生、1000 步预算、α=0.5/T=2、3 seeds；
- 不代表真实工业模型或更大数据下的表现；不把 `partial`/`not_confirmed` 包装成成功；
- 本文件为收口总结，不修改任何实验数值或历史 verdict。
