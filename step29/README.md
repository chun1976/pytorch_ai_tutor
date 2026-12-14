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

## E2 蒸馏（并入 train 阶段，CPU 实测）

| 项 | 值 |
|---|---|
| 教师 / 学生参数 | 3.4M / **0.51M** |
| 蒸馏（α=0.5, T=2）PPL | 154.5 |
| 基线（同学生、同步数、纯 CE）PPL | **101.2** |
| CE 差（蒸馏−基线） | **−0.42**，95% CI [−0.45, −0.40] |
| 判定 | **refuted**：在这个规模/预算下蒸馏显著更差 |

失败原因不作猜测：教师与学生的容量差、200 步预算、char-level 语料都可能是因素，
需要进一步实验分离；当前只记录"该配置下蒸馏无效"。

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
