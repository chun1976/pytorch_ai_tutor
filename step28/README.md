# Step 28：多 Agent 编排（路由 / 预算 / 故障隔离）

**一句话**：编排的价值不是"更多 agent"，而是**用小执行体处理大多数任务，只把难例升级**。

## 文件

| 文件 | 职责 |
|---|---|
| `agent_card.py` | AgentCard 校验（能力、端点、输入 schema、成本提示） |
| `protocol.py` | 任务状态机：`submitted|working|completed|failed|canceled` |
| `budget.py` | 三维预算：调用数 / token / 墙钟，超限抛 `BudgetExceeded` |
| `router.py` | 两级路由：先 small，`unavailable` 才升级一次；硬错误不重试 |
| `serve.py` | 把执行体暴露成 A2A 子集 peer：`/agent.json`、`/tasks`、`/tasks/{id}`、`/tasks/{id}/cancel` |
| `trace.py` | JSONL 事件：`small_ok` / `escalate` / `planner_ok` |
| `eval_multi.py` | 40 任务：单 Agent（全走 planner）vs 路由 |

## 运行

```bash
cd step28
python eval_multi.py        # → results/multi_agent.json + trace
python serve.py --port 8101 --name small --capabilities calc   # 可选：起一个 peer
```

## 实测（CPU，40 任务：30 计算 + 10 检索）

| 指标 | 单 Agent | 路由 |
|---|---|---|
| 完成率 | **1.000** | **1.000** |
| 每任务成本（单位） | 3.00 | **1.75** |
| 升级率 | — | 0.25 |
| p95 延迟 | — | 见 `results/multi_agent.json` |

- 完成率差值 CI **[0, 0]**，满足非劣界 5pp；
- 成本差值 **−1.25**（CI 不含 0），来源：计算题只走 small（成本 1），检索题才升级（1 + 3）。

## 失败边界（有测试）

1. 子执行体返回 `unavailable` → 升级一次；再失败即 `failed`；
2. **硬错误（参数错/内部错）不升级、不重试**；
3. 预算超限 → `BudgetExceeded`，不静默继续；
4. 取消是协作式：置 `canceled` 后 `should_stop()` 为真，不再产生新的工具调用；
5. 非法 AgentCard 拒绝注册（缺字段 / 能力为空 / 无 `tasks` 端点）。

## 边界与局限

- 成本单位是**人为权重**（small=1，planner=3），不是金额；换模型需重新标定；
- 任务集刻意做成"small 能处理 75%"，这是路由收益的来源，不代表真实分布；
- 未接 LLM planner：规则版先证明机制，LLM 版作为 `Q1` 的可选实验。
