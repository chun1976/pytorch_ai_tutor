# Step 29 Capstone II 报告

## 1. 四条验收

| 判据 | 通过 |
|---|---|
| completion_lift | ✅ |
| cost_not_worse_20pct | ✅ |
| one_accepted_one_rejected | ✅ |
| rollback_returns | ✅ |

## 2. 四臂完成率

| 臂 | 完成率 | 分组 | 调用/任务 | p95 ms |
|---|---|---|---|---|
| baseline | 0.0 | {'memory': 0.0, 'skill': 0.0, 'both': 0.0} | 1.75 | 0.0 |
| memory | 0.25 | {'memory': 1.0, 'skill': 0.0, 'both': 0.0} | 2.25 | 0.19 |
| skills | 0.75 | {'memory': 0.0, 'skill': 1.0, 'both': 1.0} | 1.0 | 0.77 |
| both | 0.975 | {'memory': 1.0, 'skill': 1.0, 'both': 0.95} | 1.52 | 0.14 |

## 3. 关键差值

- both − baseline 完成率：0.975（95% CI [0.925, 1.0]）
- 调用数差值：-0.225（95% CI [-0.375, -0.075]）
- 回滚后 completion：0.0，相对基线差值 CI [0.0, 0.0]
- 技能门禁：accepted=[{'name': 'chain_three', 'passed': 5, 'total': 5}] / rejected=[{'name': 'chain_three_wrong', 'passed': 0, 'total': 5}]

## 4. 说明

- 基线 = 同模型、同工具、无技能无记忆；差值只归因于技能与记忆。
- 任务集为脚本构造（10 记忆 / 10 技能 / 20 两者），提升幅度由构造决定，结论限定为“系统级验收通过”，不外推到真实分布。
