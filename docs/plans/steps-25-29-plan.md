# Step 25–29 规划：从"能调用工具"到"能累积改进"

> 依据：2026-12 三家公开文档（Anthropic memory tool / compaction、OpenAI Agents SDK sessions、
> Google ADK sessions + Memory Bank + A2A）与本仓库已实现的 Step 22。
> 核心判断：**记忆的组织是 agent 可靠性与累积改进的约束层，不是模型能力来源层。**

## 0. 共同约束

- 每步交付三件套：**一条可运行命令** + **指标 JSON** + **一条失败边界**。
- 每步先写研究问题（RQ）与判据，允许 `inconclusive`；见 `docs/research/research-protocol.md`。
- 每个新术语先进 `GLOSSARY.md`；难以回退的选择记 `docs/adr/`。
- GPU 只用于"必须训练"的部分（T4，单会话，可续跑）；其余本地 CPU + API。
- 结果必须带对照：没有对照组的"提升"一律视为噪声。

## 1. 依赖与顺序

```
25 工具协议 ──┐
              ├─> 26 记忆 II ──> 27 技能库/累积改进 ──> 29 Capstone II
28 多 Agent ──┘                      (26 + 25 的输出)
```

- **25 先做**：没有可靠的工具调用，记忆与技能都没有作用面。
- **26 是核心**：四层存储 + 冲突/遗忘/迁移。
- **27 依赖 26**：技能是"程序性记忆"，晋升必须过验证门禁。
- **28 可与 26/27 并行**：编排与成本，接口用 25 的协议。
- **29 收口**：T4 上小模型微调 + 服务 + Agent 全链路 + 累积性验收。

---

## Step 25：工具协议与调用可靠性

**目标**：把"能调工具"变成"可测量地调对工具"。

- 代码：`step25/`
  - `schema.py`：JSON Schema 校验 + 参数类型修复（缺省值、枚举、单位归一）
  - `server.py`：FastAPI 暴露 4 个工具（检索、计算、文件、天气 mock），带超时与幂等键
  - `client.py`：工具发现（类 MCP 的 `tools/list`）+ 调用 + 错误分类（参数错/超时/空结果）
  - `eval_tools.py`：50 个任务（E3 扩样），脚本策略与 LLM 策略各跑一遍
- 指标：工具选择 P/R、参数 schema 合规率、冗余调用比、任务完成率、p95 延迟
- 失败边界：工具不可用时应**显式降级**（返回可解释错误），不得静默重试 3 次以上
- 三家对照：MCP（Anthropic 主导）vs OpenAI function calling；Google 的 typed tools

## Step 26：记忆 II —— 组织、遗忘、冲突、迁移

**目标**：验证"记忆组织是关键"这一论点（A/B，可证伪）。

- 数据模型（持久记忆项）：

```json
{"id":"m_...","scope":"user|app|agent","kind":"fact|preference|procedure",
 "content":"...","evidence":3,"confidence":0.8,
 "created_at":"...","last_used":"...","ttl_days":90,
 "supersedes":"m_...","status":"active|archived|conflict",
 "reason":"写入理由（审计用）"}
```

- 代码：`step26/`
  - `store.py`：四层（working / session / durable / artifact）；短期用 SQLite(WAL)，
    长期用 SQLite 索引 + 追加日志（真相），文件仅制品（见 `docs/adr/0004`）
  - `policy.py`：写入触发、去重、冲突（supersede margin）、预算（字符上限）、遗忘（TTL + 衰减 + 冷归档）
  - `retrieve.py`：混合检索（词法 + 向量）+ 作用域过滤 + 权威/新鲜度重排
  - `bench.py`：10 会话 A/B（无记忆 vs 结构化记忆），含"错误记忆"注入
- 指标：任务成功率、**遗忘正确率**、**冲突修复率**、跨会话迁移增益、每会话 token 成本
- 失败边界：记忆冲突未修复时必须降级为"不确定"，不得编造
- 三家对照：Anthropic 文件式 memory + compaction；Google `user:/app:/temp:` 作用域；OpenAI session ≠ 事实

## Step 27：技能库与累积改进

**目标**：把"经验"变成"可复用、可验证、可回滚"的程序性知识。

- 代码：`step27/`
  - `induce.py`：从成功轨迹抽取技能候选（参数化步骤 + 前置条件）
  - `validate.py`：在留出任务上跑对照（有/无该技能），过门禁才入库
  - `registry.py`：技能版本、依赖、回滚（复用 Step 22 `continuous_dev` 语义）
- 指标：技能库净增、门禁通过率、留出任务增益（对照）、回滚次数
- 失败边界：增益置信区间跨 0 时**拒绝入库**，并记录为负结果
- 定位：这是"累积改进"唯一被承认的载体；不做无验证的权重自更新

## Step 28：多 Agent 编排与成本

> ✅ 已实现（`step28/`）。实现级规格见 `steps-28-29-spec.md`。

**目标**：编排不是堆 agent，是**路由 + 预算 + 故障隔离**。

- 代码：`step28/`
  - `agent_card.json`：能力/接口/成本描述（A2A 子集）
  - `router.py`：planner（强模型）→ executor（小模型/工具）两级路由
  - `budget.py`：token/调用/墙钟预算，超限即降级
  - `trace.py`：全链路 trace（工具调用、记忆读写、升级决策）
- 指标：升级率、每任务成本、p95 延迟、故障分类（超时/死锁/错误工具）
- 失败边界：预算耗尽必须返回部分结果 + 明确缺口，不得假装完成

## Step 29：Capstone II —— 可累积的端到端系统

> ✅ 已实现（`step29/`，CPU 验收）；GPU 训练验证中。规格见 `steps-28-29-spec.md`。

**目标**：一条命令证明"系统会随时间变好"，且可复现、可回滚。

- 链路：数据 → T4 上小模型 SFT/蒸馏 → 服务 → Agent（工具 25 + 记忆 26 + 技能 27）→ 评测 → 报告
- 验收（四项全绿才算完成）：
  1. 任务完成率相对基线提升（带 95% CI）
  2. 每任务成本与 p95 延迟不劣化超过 20%
  3. 至少一个技能入库、至少一个被拒（负结果留档）
  4. 回滚演练：撤掉技能/记忆后指标回到基线附近
- 产物：`report.md`（含运行证据）+ `metrics.json` + handoff zip

---

## 统一验收（所有步骤）

| 项 | 要求 |
|---|---|
| 命令 | `cd stepNN && python <entry>.py ...` 可独立运行 |
| 指标 | `results/*.json`，字段稳定 |
| 失败边界 | 写进文档，且有测试覆盖 |
| 术语 | 新词进 GLOSSARY |
| 决策 | 难回退的选择记 ADR |

## 风险与反例（提前写死）

- **记忆不是能力**：Step 26 若 A/B 无显著差异，如实写负结果，不改叙事。
- **技能会过拟合**：门禁必须留出任务；训练集上"变好"不算。
- **多 Agent 常常更慢更贵**：Step 28 必须给出"不用多 Agent"的对照。
- **benchmark ≠ 生产**：所有指标标注任务集来源与规模。

---

## 补规划 A：领域续训（原路线图 Step 15）

不是新章节，在 `step12` 里补一节实验：

- **起点**：`step12/checkpoints/latest.pt`（tiny）；
- **数据**：`data_sample/` 中挑一个子领域（如某类文本），与通用语料 1:1 混合；
- **训练**：继续预训练 200 步（seq 256，CPU 约 2 分钟）；
- **指标**：领域留出 PPL、通用留出 PPL、困惑度变化；
- **验收**：领域 PPL 下降 ≥10%，通用 PPL 不劣化 >5%；否则记录负结果；
- **产物**：`step12/results/domain_adapt.json` + 一段报告。

## 补规划 B：蒸馏（原路线图 Step 17，并入 Step 29）

- **教师**：`step12` 的 small（7.4M）；**学生**：tiny（3.4M）；
- **损失**：`α·CE + (1−α)·T²·KL(teacher||student)`，`T=2`，`α=0.5`（各做一次消融）；
- **对照**：同参数量的 from-scratch 学生；
- **指标**：学生 PPL、参数量、吞吐（tok/s）、与教师的差距；
- **验收**：学生在参数量减半时 PPL 不高于 from-scratch 基线，且报告 95% CI；
- **预算**：T4 单卡 <30 分钟；失败照实记录（蒸馏不总是有效）。
