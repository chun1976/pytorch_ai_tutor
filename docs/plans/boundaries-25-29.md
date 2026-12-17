# Step 25–29 边界规划（先边界，后细节）

原则：边界写死，细节可迭代。任何"顺手加一点"的冲动，先回答它落在哪条边界里。

## 1. 课程边界：做什么 / 不做什么

| 步骤 | 做 | 明确不做 |
|---|---|---|
| 25 工具 | 4 个工具、JSON Schema 校验、错误分类、20 任务评测 | 不做完整 MCP 兼容（只留 adapter）、不做鉴权/计费/流式 |
| 26 记忆 | 四层存储、写入策略、冲突、遗忘、10 会话 A/B | 不做托管记忆服务、不做多租户隔离、不做向量数据库集群 |
| 27 技能 | 从轨迹抽取、留出验证、入库/回滚 | 不做无验证的权重自更新、不做自动改 prompt 的自举 |
| 28 多 Agent | A2A 子集（AgentCard/任务状态/取消）、预算、trace | 不做跨厂商互通认证、不做分布式共识 |
| 29 Capstone | T4 小模型训练 + 服务 + Agent 全链路 + 回滚演练 | 不做大规模预训练、不做多机训练、不做线上灰度 |

## 2. 接口边界（契约先定）

**工具调用**

```json
// request
{"tool":"kb_search","arguments":{"query":"..."},"timeout_ms":3000,"idempotency_key":"..."}
// response
{"ok":true,"result":{...},"error":null,"meta":{"elapsed_ms":42,"attempt":1}}
// error taxonomy（固定，不允许新增字符串）
"invalid_arguments" | "timeout" | "not_found" | "unavailable" | "internal"
```

**记忆条目**：见 `steps-25-29-plan.md`；额外约束——每条必须有 `reason`，否则拒写。

**技能**：`{name, version, precondition, steps[], validated_on, gain_ci, status}`；
`gain_ci` 下界 ≤ 0 时状态只能是 `rejected`。

**AgentCard（28）**：`{name, capabilities[], endpoints, input_schema, cost_hint}`；
任务状态固定为 `submitted|working|completed|failed|canceled`，不允许自定义。

## 3. 数据边界

- 存储：**SQLite 热索引 + 追加日志为真相**；文件只用于制品与审计导出。
  （依据：`docs/agent/memory-storage.md` 的 20k 条实测，纯文件查询线性退化到 248 ms/次。）
- 作用域：`user|app|agent` 三档，等价 Google 的 `user:/app:/temp:`，但 `temp` 不入库。
- 保留：记忆默认 TTL 90 天；`status=archived` 保留可追溯，不物理删除。
- 隐私：仓库内只存合成数据；真实用户数据一律不落盘（课程演示用 mock）。

## 4. 评测边界

- 任务集：25 用 50 个脚本化任务（原 20 + 扩样 30）；26 用 10 会话 × 12 任务；27 留出 20% 任务。
- 统计：报告二项比例 + 95% CI；CI 跨 0 的增益一律记为"未证明"。
- 对照：25 对照"无 schema 校验"；26 对照"无结构记忆"；27 对照"无技能"；28 对照"单 Agent"。
- 外推：所有结论标注"任务集规模"，不写"在真实生产中有效"。
- 无结论：允许 `inconclusive`，但必须写清判据、样本量与停止原因；禁止事后调阈值。

## 5. 资源边界

| 资源 | 上限 | 用途 |
|---|---|---|
| Kaggle T4 | 单次会话 ≤ 2h，周 ≤ 10h | 29 的小模型训练与端到端 |
| LLM API | 每次评测 ≤ 200 次调用 | 25/26/28 的 LLM 策略 |
| 本地 CPU | 单步 ≤ 10min | 25/26/27/28 的脚本策略与单测 |

超限行为：**降级并记录**，不静默等待。

## 6. 失败边界（必须测试覆盖）

| 场景 | 期望 |
|---|---|
| 工具超时 | 返回 `timeout`，一次重试后放弃，agent 显式说明缺口 |
| 工具参数缺失 | `invalid_arguments`，附带字段路径 |
| 记忆冲突 | 不猜，标 `conflict` 并降级为"不确定" |
| 记忆过期 | 检索不到即视为未知，不复活 |
| 技能验证不过 | 状态 `rejected`，保留负结果 |
| 预算耗尽 | 返回部分结果 + 缺口，不假装完成 |
| 子 Agent 失联 | 主 Agent 标记 `failed`，不阻塞其余任务 |

## 7. 明确的非目标

- 不做"通用 agent 平台"；不做模型训练框架；不做 UI。
- 不追求与 MCP/A2A 规范的完整兼容——只保留可验证的子集，并在文档标注差异。
- 不承诺"记忆让模型更聪明"；只测任务成功率、遗忘、冲突、迁移四个指标。
