# P0：已有 Checkpoint / Dev 曲线 Pareto 分析（#22 前置）

> **后续**：针对“中间 checkpoint 未保存、中间 test Pareto 未验证”的遗留问题，已起草新预注册
> `docs/research/p0-intermediate-checkpoint-preregistration.md`（**FROZEN 2026-12-25；Gate 3 通过；T4 结果 `not_confirmed`，见 `p0-intermediate-checkpoint-results.md`：最终 step1000 两轴最优，无更优中间 checkpoint**）。

> 目的：在冻结 #22（Parameter-Isolated Domain Adaptation）协议前，检查 #21b/#21c/#21d
> 已有 checkpoint 与 dev 曲线中是否遗漏了更优 Pareto 点。  
> 范围：只分析已归档数据，不训练、不跑 GPU、不修改任何旧结果。

## 1. 已有 checkpoint 盘点

| 实验 | 归档位置（Kaggle 输出，不提交 git） | 本地结果中的清单 | checkpoint 数量 | 保存步数 |
|---|---|---|---|---|
| #21b uniform 20% | `waynechun/torch-ai-tutor-domain-replay` / `domain_replay_out/checkpoints/` | `domain_replay_manifest.json` + `domain_replay.json` | 13（4 臂 ×3 seeds + teacher） | **仅最终 step 1000** |
| #21c uniform 10% | `waynechun/torch-ai-tutor-domain-replay10` / `domain_replay10_out/checkpoints/` | `domain_replay_10_manifest.json` + `domain_replay_10.json` | 13（4 臂 ×3 seeds + teacher） | **仅最终 step 1000** |
| #21d late 10% | `waynechun/torch-ai-tutor-domain-replay-late` / `domain_replay_late_out/checkpoints/` | `domain_replay_late_manifest.json` + `domain_replay_late.json` | 13（4 臂 ×3 seeds + teacher） | **仅最终 step 1000** |

- 三档共 39 个已归档 `.pt`，每个文件的 SHA256/字节数已在各自 manifest 中记录；
- **没有保存中间步 checkpoint**（200/400/600/800 步只有曲线数值，没有权重文件）；
- 仓库中不提交 `.pt` 大文件；需要本地复核 checkpoint 时按 `distillation-verifiable-data.md` 的
  `kaggle kernels output` 命令拉取并核对 SHA256。

## 2. Dev 曲线单调性分析

数据来源：三份结果 JSON 的 `dev_curves`，每 200 步记录一次（200/400/600/800/1000）。
`replay_kd` 同时记录 `domain_dev` 与 `general_dev`；其他臂记录各自 dev（domain_base/domain_kd 为
domain dev，general_base 为 general dev）。

检查结果（全部 3 seeds × 3 实验）：

- `domain_base`（3 seeds × 3 实验）：domain dev CE 单调不增，末点 1.8882 / 1.8538 / 1.8731（#21b/#21c/#21d 相同）；
- `domain_kd`（3 seeds × 3 实验）：domain dev CE 单调不增，末点 1.8183 / 1.7821 / 1.8071；
- `general_base`（3 seeds × 3 实验）：general dev CE 单调不增，末点 2.0153 / 1.9778 / 1.9812；
- `replay_kd`（3 seeds × 3 实验，每 seed 两条曲线）：domain dev 与 general dev CE **均**单调不增：
  - #21b：D 2.4998/2.5157/2.5272 → 1.8613/1.8178/1.8510；G 2.7601/2.7849/2.7702 → 2.1617/2.1258/2.1411；
  - #21c：D 2.5046/2.4986/2.5088 → 1.8265/1.8021/1.8284；G 2.8265/2.8222/2.8214 → 2.2261/2.2096/2.2440；
  - #21d：D 2.4578/2.4683/2.4869 → 1.8306/1.8001/1.8237；G 2.9034/2.8742/2.9113 → 2.1734/2.1349/2.1686。
- 汇总：**45/45 条标量 dev 曲线全部单调不增**（3 实验 × (3+3+6+3) 条 = 45）。

## 3. 结论

1. **在已记录的 dev 指标上，最终 step 1000 是每条曲线的最小点**：对 `replay_kd`，domain dev 与
   general dev 同时下降，因此沿其训练轨迹，较早步不存在同时在两个 dev 指标上更好的点；
   其他臂最终点也优于自身早期点；
2. **不存在未检查的“更优最终 checkpoint”**：三档结果使用的就是各自最终 step 1000 权重，
   所有 13 个 checkpoint 的 SHA 已在 manifest 中；
3. **不能完全排除未保存的中间 checkpoint 在 test 上存在更优 Pareto 点**：
   - 中间步没有权重文件，无法重新在 test 上评测；
   - 非 replay 臂只记录了自己 dev 集的曲线（没有记录 domain_kd 的 general dev 或
     general_base 的 domain dev），无法从 JSON 直接重建中间步的完整 benefit/retention；
   - dev 曲线只是诊断，不能替代 test 判据；
4. 因此 #22 可以直接以 **最终 checkpoint** 作为对照基线（#21b/#21c/#21d 的最终结果有效），
   不需要为了 P0 重新训练或补跑 GPU；若未来要研究“中间 checkpoint Pareto”，需要新预注册并
   显式保存中间权重与双 dev 曲线。

## 4. 对 #22 协议冻结的输入

- 基线保持 #21b/#21c/#21d 的最终 step 1000 结果与完整可验证数据包；
- #22 使用相同数据 SHA、教师/准入门槛、测试集/块级 bootstrap、3 seeds；
- P0 未发现已有 checkpoint 的遗漏优势，因此 #22 的比较基准不需要改动；
- 中间 checkpoint 研究不纳入 #22 首轮，作为未来独立实验边界。

## 5. 复算/检查命令

```bash
# 校验三档数据包仍可重算（均退出 0）
.env/bin/python step29/verify_replay.py --result step29/results/domain_replay.json \
  --blocks step29/results/domain_replay_blocks.npz \
  --provenance step29/results/domain_replay_provenance.json --check-fingerprints
.env/bin/python step29/verify_replay.py --result step29/results/domain_replay_10.json \
  --blocks step29/results/domain_replay_10_blocks.npz \
  --provenance step29/results/domain_replay_10_provenance.json --check-fingerprints
.env/bin/python step29/verify_replay.py --result step29/results/domain_replay_late.json \
  --blocks step29/results/domain_replay_late_blocks.npz \
  --provenance step29/results/domain_replay_late_provenance.json --check-fingerprints
```

- 三档 `domain_replay*_manifest.json` 中列出 13 个 checkpoint 的路径/SHA256；
- 数据/结果文件不改写。
