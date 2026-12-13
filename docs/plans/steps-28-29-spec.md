# Step 28/29 详细规格（可开工）

> **状态（2026-12）**：28 与 29 均已实现；本文保留为验收口径，实现见 `step28/README.md`、`step29/README.md`。

> 设计层文档：接口、文件、指标、验收、失败边界、预算。实现时按此写代码，不在此处改口径。

## 共同约束

- 环境：单卡 T4 / 双卡上限；本地 CPU 只跑 smoke；
- 预算：Step 28 API ≤200 次调用；Step 29 单次 T4 ≤2 小时；
- 每章交付：入口命令 + `metrics.json` + 失败边界测试；
- 结论必须带对照与 95% CI，允许 `inconclusive`。

---

# Step 28：多 Agent 编排

## 28.1 目标

验证"路由 + 预算 + 故障隔离"是否优于单 Agent；**不是**堆 agent 数量。

## 28.2 文件与职责

```
step28/
├── agent_card.py     # AgentCard 校验（name/capabilities/endpoints/schema/cost_hint）
├── protocol.py       # 任务状态机：submitted→working→completed|failed|canceled
├── serve.py          # FastAPI：/agent.json, /tasks, /tasks/{id}, /tasks/{id}/cancel
├── router.py         # planner→executor 两级路由 + 升级规则
├── budget.py         # token/调用/墙钟预算，超限降级
├── trace.py          # JSONL 事件：tool_call / handoff / escalate / budget_hit
├── eval_multi.py     # 20 任务：单 Agent vs 路由；输出 metrics.json
└── README.md
```

## 28.3 协议（A2A 子集，固定）

```json
// GET /agent.json
{"name":"executor-small","capabilities":["calc","kb_search"],
 "endpoints":{"tasks":"/tasks"},"input_schema":{"type":"object"},
 "cost_hint":{"per_call_usd":0.0,"p95_ms":50}}

// POST /tasks  {"task":"...", "budget":{"calls":8,"wall_ms":10000}}
// → {"id":"t_...","state":"submitted"}
// GET /tasks/{id} → {"id","state","result","error","usage":{"calls":3,"ms":820}}
// POST /tasks/{id}/cancel → 204
```

- 状态只允许：`submitted|working|completed|failed|canceled`；
- 错误码沿用 `step25`：`invalid_arguments|timeout|not_found|unavailable|internal`；
- 子 Agent 失联 → 主 Agent 标 `failed`，**不得阻塞**其它任务。

## 28.4 路由与预算

- planner（LLM 或规则）决定：直接答 / 调工具 / 派给子 Agent；
- 升级规则：子 Agent 返回 `unavailable` 或 2 次失败 → 升级一次，再失败即 `failed`；
- 预算耗尽：返回**部分结果 + 明确缺口**，不假装完成。

## 28.5 指标（写死公式）

| 指标 | 定义 |
|---|---|
| 完成率 | 状态 `completed` 且校验通过 / 总任务 |
| 升级率 | `escalate` 事件数 / 总任务 |
| 每任务成本 | Σ(calls) 与 Σ(tokens)，分 planner/executor 统计 |
| p95 延迟 | 任务端到端墙钟 |
| 故障分类 | timeout / invalid_arguments / unavailable / internal 计数 |

## 28.6 验收

- 对照：单 Agent 完成同样 20 个任务；
- 判据：完成率不低于单 Agent（非劣界 5pp），且每任务成本可解释（允许更高，但需说明换来了什么）；
- 不达标：记录负结果，不调任务集凑数。

## 28.7 失败边界（必须测试）

1. 子 Agent 超时 → `failed` + 错误码，主流程继续；
2. 预算耗尽 → 部分结果 + `budget_hit` 事件；
3. 取消 → 状态 `canceled`，不再产生 tool_call；
4. 非法 AgentCard → 拒绝注册，返回 `invalid_arguments`。

---

# Step 29：Capstone II —— 可累积的端到端系统

## 29.1 目标

证明"系统会随时间变好，且可回滚"；与 Step 23 的区别：23 证明链路能跑，29 证明**改进可验证**。

## 29.2 文件与阶段

```
step29/
├── pipeline.py       # 阶段编排（复用 step23 的 run/resume 语义）
├── train_small.py    # T4：SFT 或蒸馏（E2），产出 students
├── agent_stage.py    # 组装 25 工具 + 26 记忆 + 27 技能
├── eval_suite.py     # 20 个留出任务，两次运行（基线 / 带技能+记忆）
├── rollback.py       # 撤掉技能与记忆，重跑同一批任务
├── configs/{tiny.yaml, cloud.yaml}
└── report 生成（复用 step23/capstone_report.py 的模式）
```

阶段：`prepare → train → serve → agent → eval → rollback → report`，每阶段可 `--only/--force`。

## 29.3 四类产物

1. `metrics.json`：完成率、成本、延迟、记忆命中、技能使用；
2. `report.md`：含运行证据（manifest）与"实测 vs 预期"；
3. `manifest.json`：设备、commit、config hash、checkpoint sha256；
4. `handoff.zip`：报告 + 指标 + 日志。

## 29.4 验收（四项全绿）

| # | 判据 |
|---|---|
| 1 | 完成率相对基线提升，差值 95% CI 下界 > 0 |
| 2 | 每任务成本与 p95 延迟不劣化超过 20% |
| 3 | 至少 1 个技能入库、至少 1 个被拒（负结果留档） |
| 4 | 回滚演练：撤掉技能/记忆后，指标回到基线 ±5pp 内 |

任一不满足 → 记录为未达成，不修改判据。

## 29.5 预算与降级

- T4 单次 ≤2h；队列不可控时允许 `--skip-train`（用已有 checkpoint）完成链路验收；
- CPU tiny 档 ≤10 分钟，作为 smoke；
- API ≤200 次调用；超限直接失败而不是静默重试。

## 29.6 失败边界

1. 训练失败 → 保留上一步产物，`--skip-train` 仍可验收链路；
2. 技能验证不过 → 拒绝入库，报告写原因；
3. 回滚后指标未回落 → 说明技能/记忆并非增益来源，结论改为"未证明"；
4. 任何阶段超时 → 保留日志与 state，支持续跑。

---

## 依赖顺序

```
25 工具 ──┐
26 记忆 ──┼─→ 27 技能 → 28 多 Agent → 29 Capstone II
24 蒸馏（并入 29 的 train 阶段）
```

## 与路线图的关系

对应 36 项能力的 Step 31（Agentic 小模型）与 Step 24（产品化闭环）；
判定与落点见 `roadmap-matrix.md`，不新增章节编号。
