# Step 22：Agent 工程化（构建、记忆、知识、持续演化）

> **状态**：✅ v1 已实现（核心循环 / 工具 / 三层记忆 / 记忆→知识 / CoT / 组合 / 版本门禁 / 伴生最小版）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 22
> **依赖**：Step 21 的 BM25 思路；SiliconFlow 的 OpenAI 兼容接口（policy）；本机 CPU 即可
> **教程**：[step-22-agent.md](step-22-agent.md)

---

## 1. 范围（先说自己没做什么）

| 规划模块 | 状态 | 说明 |
|---|---|---|
| 22.1 Agent 核心（状态/工具/ReAct/停止条件） | ✅ 实现 | `agent_core.py` |
| 22.2 基于 π 的 Agent（JSON/重试/错误恢复） | ⚠️ 部分 | 本地 π 是 char-level 模型，不能当 policy；改用 **SiliconFlow Qwen3-8B**，JSON 约束/重试/校验按规划实现（`policy_llm.py`） |
| 22.3 Agent-as-Tool / Planner-Executor | ✅ 最小实现 | `agent_compose.py`，各有 1 个可测点 |
| 22.4 三层记忆（工作/情景/语义） | ✅ 实现 | `memory.py`：session、DIRECTIVE/FACT/EPISODE、字符预算、去重计数、衰减、巩固 |
| 22.5 记忆 → 知识 | ✅ 实现 | `memory_to_knowledge.py`：支持度、置信度、取代/拒绝冲突 |
| 22.6 CoT / self-consistency | ✅ 基础版 | `cot.py`：多数投票 + 一致率；LLM 轨迹由 policy 输出 |
| 22.7 知识存储与使用 | ✅ 实现 | `knowledge.py`：三元组 + 置信度 + supersede 链 + 检索；作为 `search_kb` 工具 |
| 22.8 记忆生命周期 | ✅ 基础版 | 巩固/衰减/遗忘在 `memory.py`；权限/多 Agent 共享/迁移**未实现** |
| 22.9 持续开发 | ✅ 最小实现 | `continuous_dev.py`：版本注册 + 评测门禁 + 回滚 |
| 22.10 伴生/共生 Agent | ✅ 最小实现 | `companion.py`：profile + 主动建议 + **必须显式同意**才执行；不宣称长期关系 |
| tool_data / tool_sft（对 π 做 LoRA） | ❌ 未实现 | 本地 π 无法产生可用工具调用；用 API 模型替代，避免"训练一个必然失败的模型" |

---

## 2. 目录

```
step22/
├── agent_core.py          # Message/Step/ToolRegistry/ReActLoop/ScriptedPolicy
├── tools.py               # calculator(安全 AST) / search_kb / weather(mock) / remember / recall
├── memory.py              # SQLite：session、三类记忆、字符预算、去重计数、衰减、巩固
├── knowledge.py           # 事实库：置信度、冲突取代、检索
├── memory_to_knowledge.py # 规则抽取 + 支持度验证 + 晋升
├── cot.py                 # 多数投票 / 一致率 / CoT prompt
├── policy_llm.py          # 策略层：SiliconFlow + 离线 reference；JSON 约束/别名/单引号兜底/重试
├── agent_compose.py       # Agent-as-Tool / Planner-Executor
├── continuous_dev.py      # 版本注册 / 门禁 / 回滚
├── companion.py           # profile / 主动建议 / 同意门
├── agent_eval.py          # 脚本套件 / 记忆消融 / 知识晋升（--llm 跑真实模型）
└── results/agent_eval*.json
```

---

## 3. 借鉴 hindsight-api 的哪些部分

| 概念 | hindsight-api | 本仓库 v1 |
|---|---|---|
| Session | 归属 + 生命周期，不是聊天记录 | `MemoryStore.open_session/close_session`，同样只存归属与状态 |
| 类别 | DIRECTIVE / FACT / EPISODE | 同名三类 |
| 上下文 | `{directives,facts,episodes,usage_hint,budget}`，**按字符计** | 同结构；`usage_hint` 固定串；`by_section` 单位也是字符 |
| 出口规则 | `used==0 ∧ candidates>0 ⇒ INVALID_BUDGET` | 同规则（`InvalidBudget`） |
| 溯源 | `provenance` + `confidence` 透传 | 每条记忆带 provenance，事实带 sources |
| 去重 | 内容 hash 去重 | 去重同时 **累计 support**（改进：晋升需要证据计数） |
| 衰减/遗忘 | 不在服务内 | 本仓库补 `decay/forget`、`consolidate` |
| 记忆→知识 | 不在服务内 | 本仓库补支持度 + 置信度 + 冲突取代 |

**没有照搬**：没有引入 MCP 传输、tokenizer/embedding、Postgres/pgvector；本实现是单文件 SQLite，
为了课程可离线复现。语义对齐、工程实现不同。

---

## 4. 实测（CPU + 硅基流动）

### 4.1 脚本策略（离线，CI 基线）

| 任务 | 结果 | 步数 |
|---|---|---|
| 单步计算 | ✅ 60 | 2 |
| 天气 | ✅ 北京晴，18°C | 2 |
| 先算后答 | ✅ 42 | 2 |
| 参数错误后恢复 | ✅ 10 | 3 |

**成功率 4/4**（`results/agent_eval.json`）。

### 4.2 记忆消融

| 条件 | 命中偏好 | 说明 |
|---|---|---|
| 注入记忆上下文 | ✅ | `budget.used=24`，directive 11 + fact 13 字符 |
| 不注入 | ❌ | 同一策略回答默认值 |

### 4.3 记忆 → 知识

两条 episode 支持 `beta=0.1`、两条支持 `beta=0.5`（去重后 support 各为 2）：

- `beta=0.1` 晋升，置信度 0.7；
- `beta=0.5` 同置信度 → **conflict_rejected**（不覆盖，保留冲突记录）。

### 4.4 真实模型策略（Qwen3-8B，免费）

| 指标 | 值 |
|---|---|
| 任务成功率 | **2/2** |
| 调用 / 重试 | 4 / 0 |
| tokens | 1003 prompt + 885 completion |
| 耗时 | 29.6s |

一次真实失败促成了一个修复：模型传 `city="北京"`，mock 工具只认 `beijing`，工具返回"没有数据"，
模型随后诚实收尾为失败。加上中英文别名后 2/2。**工具参数归一化是 Agent 的一部分**，不是脏活。

---

## 5. 运行

```bash
cd step22 && source ../.env/bin/activate
export CUDA_VISIBLE_DEVICES=""

python agent_eval.py                       # 离线：脚本 + 记忆消融 + 知识晋升
export SILICONFLOW_API_KEY=sk-...          # 可选：真实 policy
python agent_eval.py --llm --llm-tasks 2
python policy_llm.py --offline "北京天气如何"   # 离线走一遍解析/校验/循环
```

产物：`results/agent_eval.json`、`results/agent_eval_llm.json`。

---

## 6. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step22_agent.py -q
# 20 passed
```

覆盖：计算器安全（拒绝名字/属性/调用）、工具 schema 校验、循环停止与错误恢复、重复错误熔断、
session 校验/关闭后拒写/身份不匹配、去重计数 support、字符预算与 `usage_hint`、
`InvalidBudget`、衰减遗忘、知识合并/取代/拒绝、晋升的支持度、CoT 多数投票、
JSON 提取与重试、Agent-as-Tool、Planner、版本门禁与回滚、伴生同意门。

---

## 7. 局限

- 本地 π 未被使用：Step 12/13 的 char 级模型不具备工具调用能力；这是事实，不是省事。
- 记忆检索是词面打分（重叠 + 新近 + 强度），不是向量检索；跨语言/同义改写会漏。
- 知识抽取是正则规则，覆盖范围窄；真实系统需要 LLM 抽取 + 人工抽检。
- 多 Agent 共享、记忆迁移、权限模型未实现；伴生只到"建议 + 同意"，没有长期关系评估。
- LLM 策略只测了 2 个任务，样本不足以下"Agent 能力"的结论；结果仅是管线可用。
