# Step 22：Agent 工程化（构建、记忆、知识、持续演化）

> **状态**：📝 规划中（尚未实现）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 22
> **依赖**：Step 13/14 的 SFT/DPO 策略模型；Step 17 的服务；Step 21 的 RAG（可作为工具/知识源）
> **运行设备**：SFT/推理建议云端 GPU（≥8GB）；Agent 循环、记忆与知识模块可在 CPU 调试
> **目标**：从 0 实现 Agent，再基于策略模型 π 构建 Agent，进一步在 Agent 之上构建 Agent；并打通记忆 → 知识 → 思维链 → 知识使用的闭环。

---

## 1. 章节结构

```
22.1 从 0 构建 Agent
     状态机 / 消息 / 工具注册 / ReAct 循环 / 停止条件

22.2 基于策略模型 π 构建 Agent
     Step 13 的 SFT/DPO 作为 policy；function calling 数据与 SFT；
     JSON 约束、解析、重试、错误恢复

22.3 在 Agent 之上构建 Agent
     Agent-as-Tool、Planner-Executor、Critic/Reflector、多 Agent 编排

22.4 Agent 记忆
     工作记忆 / 情景记忆 / 语义记忆；写入、检索、压缩、遗忘、去重

22.5 记忆 → 知识
     轨迹抽取事实/规则、验证、冲突消解、写入知识库

22.6 知识：思维链构建
     CoT / self-consistency / 验证；把隐式推理沉淀为可复用知识

22.7 知识的存储与使用
     结构化知识（三元组/规则/流程）与非结构化知识（文档/向量）；
     检索注入、工具化、版本管理

22.8 Agent 记忆管理
     生命周期：巩固 / 衰减 / 遗忘 / 权限 / 多 Agent 共享 / 迁移

22.9 持续开发
     反馈飞轮 / 版本化 / 评测门禁 / 灰度发布 / 回滚 / 监控

22.10 伴生 / 共生 Agent
     长期关系、共享记忆、主动性、信任边界、人与 Agent 互增强

22.11 知识补充
     哲学与逻辑、元认知、自主学习
```

---

## 2. 学习目标

1. 不依赖 LangChain/LlamaIndex，从 0 写出可测试的 Agent 循环
2. 用自己训练的 π（SFT/DPO）驱动工具调用，而不是只调 API
3. 理解 Agent-as-Tool 与层级 Agent 的收益与失控风险
4. 设计三类记忆的存储结构、写入策略与检索方式
5. 把「记忆」提炼为「知识」，并处理冲突、过期与置信度
6. 用思维链提升多步任务成功率，并评估其真实增益
7. 让知识可检索、可引用、可版本化、可被工具调用
8. 建立哲学/逻辑、元认知与自主学习的基础，理解「知识、置信度、自我改进」的边界
9. 设计记忆生命周期：巩固、遗忘、权限、多 Agent 共享与迁移
10. 建立持续开发闭环：反馈飞轮、版本化、评测门禁、灰度与回滚
11. 理解伴生/共生 Agent 的信任边界、主动性控制与长期评估

---

## 3. 交付物

```
step22/
├── agent_core.py          # 从 0：State/Message/ToolRegistry/ReAct loop
├── tools.py               # 工具 schema、注册、执行、mock（calculator/weather/search）
├── policy_agent.py        # 基于 π 的 Agent：prompt、JSON 解析、约束、重试
├── tool_data.py           # function calling 训练/评测数据
├── tool_sft.py            # 对 π 做 LoRA SFT（复用 Step 13 栈）
├── agent_compose.py       # Agent-as-Tool / Planner-Executor / Critic
├── memory.py              # 工作/情景/语义记忆的接口与策略
├── memory_store.py        # SQLite/JSONL/向量存储、去重、遗忘、冲突
├── memory_to_knowledge.py # 轨迹 → 事实/规则，验证后入库
├── knowledge.py           # 知识库：三元组/规则/流程/文档
├── cot.py                 # CoT / self-consistency / 验证器
├── knowledge_use.py       # 检索注入、知识工具化、引用
├── memory_manager.py      # 记忆生命周期：巩固/衰减/遗忘/权限/迁移
├── continuous_dev.py      # 反馈飞轮、版本注册、评测门禁、灰度/回滚
├── companion_agent.py     # 伴生/共生：用户 profile、共享记忆、主动建议
├── agent_eval.py          # 任务成功率/记忆命中/知识一致性
├── configs/
│   └── default.yaml
├── requirements.txt
├── step-22-agent.md
└── tests/test_step22_agent.py
```

---

## 4. 各模块实现要点

### 4.1 从 0 构建 Agent

- `State`：`messages`、`scratchpad`、`step`、`budget`、`last_error`
- `ToolRegistry`：名称 → schema + 执行函数；参数校验
- `ReActLoop`：
  1. 组装 prompt（系统指令 + 工具 schema + 历史）
  2. 模型输出：`thought` / `tool_call` / `final`
  3. 解析 → 执行 → 回填 observation
  4. 达到 `max_steps`、预算耗尽或 `final` 时停止
- 错误处理：解析失败、工具异常、超时；最多重试 N 次
- **验收**：mock 工具下完成 2 步任务；循环可单测

### 4.2 基于策略模型 π 构建 Agent

- π = Step 13 的 SFT/DPO checkpoint（或 Step 12 的 base + SFT）
- `tool_data.py` 生成「问题 → tool_call」样本（含错误调用负样本）
- `tool_sft.py`：LoRA 微调 π，保持可训练比例 < 5%
- `policy_agent.py`：
  - 约束 JSON 输出（模板/正则/受限解码）
  - 解析失败时回填错误并重试
  - 工具名/参数校验
- **验收**：工具名准确率 > 90%，参数 exact match > 80%

### 4.3 在 Agent 之上构建 Agent

- **Agent-as-Tool**：把子 Agent 注册成工具，主 Agent 只负责编排
- **Planner-Executor**：Planner 拆解任务，Executor 逐步执行
- **Critic/Reflector**：检查结果、触发重试或换工具
- **多 Agent**：消息总线/共享状态；限制深度与总步数，防止递归失控
- **验收**：嵌套 Agent 完成 3 步任务；深度/预算限制生效

### 4.4 Agent 记忆

| 类型 | 内容 | 存储 |
|------|------|------|
| 工作记忆 | 当前任务上下文、scratchpad | 内存 |
| 情景记忆 | 历史轨迹（成功/失败） | SQLite/JSONL |
| 语义记忆 | 事实、偏好、规则 | 结构化表 + 向量索引 |

- 写入策略：重要性打分、去重（hash/相似度）、摘要压缩
- 检索：BM25/向量/时间衰减混合；按任务注入 top-k
- 遗忘：TTL、容量上限、冲突时降权
- **验收**：重复问题命中记忆；过期/冲突条目被正确处理

### 4.5 记忆 → 知识

- 从轨迹抽取：
  - 事实（「用户偏好中文」）
  - 规则（「查天气必须先问城市」）
  - 流程（「先检索再计算」）
- 验证：与现有知识一致性、来源置信度、人工抽检
- 冲突消解：时间优先/来源优先/置信度加权
- 写入 `knowledge.py`，保留 provenance（来自哪条轨迹/文档）
- **验收**：抽取精确率可抽检；冲突条目不覆盖高置信知识

### 4.6 知识：思维链构建

- CoT prompting：显式 `thought` 步骤
- self-consistency：多次采样投票
- 验证器：数值/事实/格式检查
- 沉淀：把稳定推理模板写入知识库（规则/流程），而不是只留在 prompt
- **验收**：多步任务成功率提升可量化；错误案例分析

### 4.7 知识的存储与使用

- 结构化：三元组、规则表、流程 DAG
- 非结构化：文档/向量（复用 Step 21）
- 使用：
  - 检索注入 prompt（带引用）
  - 知识工具化（`lookup_knowledge(query)`）
  - 版本管理：知识条目带 version/provenance
- **验收**：知识注入后答案准确率提升；引用可追溯

### 4.8 Agent 记忆管理（Memory Management）

记忆不是「写进数据库就完了」，需要完整生命周期：

```
写入 → 巩固（consolidate）→ 检索 → 衰减/遗忘 → 归档/迁移/删除
```

| 能力 | 要点 |
|------|------|
| 分层 | 工作记忆 / 情景记忆 / 语义记忆 / 程序性记忆（技能/流程） |
| 巩固 | 轨迹摘要、事实抽取、相似条目合并、去重 |
| 遗忘 | TTL、容量上限、低价值淘汰、用户主动删除 |
| 冲突 | 时间优先 / 来源优先 / 置信度加权 |
| 权限 | 用户/租户隔离、敏感字段脱敏、可审计 |
| 多 Agent 共享 | 命名空间、读写权限、版本、冲突合并 |
| 迁移 | schema 版本、导出/导入、回滚 |

**指标**：记忆命中率、检索 precision、污染率、延迟、存储增长。

**模块**：`memory_manager.py`（巩固/衰减/遗忘/权限/迁移）。

**部署形态**：Mini PC（SQLite/sqlite-vec）、Mac Studio（SQLite/LanceDB）、DGX Spark（Postgres+pgvector/Qdrant）；
拓扑与配置见 [docs/deployment-hardware.md](../docs/deployment-hardware.md)。

### 4.9 持续开发（Continuous Development）

Agent 上线后仍需持续迭代，但必须有门禁：

```
反馈采集 → 数据清洗 → 评测/回归 → 训练或知识更新 → 灰度发布 → 监控 → 回滚
```

- **反馈来源**：用户反馈、失败轨迹、线上日志、人工抽检
- **数据飞轮**：只把验证过的样本进入训练/知识库
- **版本化**：prompt / model / knowledge / memory schema 四个版本独立
- **门禁**：离线指标 + 回归集 + 安全/隐私检查，全部通过才可发布
- **发布**：canary/灰度、按租户分流、一键回滚
- **监控**：任务成功率、拒答率、延迟、成本、错误分类
- **防遗忘**：旧任务回放 + 固定回归集

**模块**：`continuous_dev.py`（反馈入库、版本注册、eval gate、灰度/回滚）。

### 4.10 伴生 / 共生 Agent

- **伴生 Agent（companion）**：长期陪伴个人用户，持续积累偏好与记忆，主动提供建议
- **共生 Agent（symbiotic）**：人与 Agent 互相增强；多个 Agent 长期协作（planner/executor/critic）

设计要点：

| 维度 | 问题 | 机制 |
|------|------|------|
| 记忆所有权 | 谁能读/写/删？ | 用户授权、分区、可导出/删除 |
| 主动性 | 何时该主动？ | 打扰成本、置信度阈值、静默时段 |
| 可控性 | 用户能否纠正？ | 可编辑记忆、反馈入口、撤销 |
| 可解释 | 为什么这样建议？ | 引用记忆/知识 provenance |
| 依赖风险 | 是否会过度依赖？ | 能力保留、提醒、退出机制 |
| 多 Agent 共生 | 如何长期协作？ | 共享知识、角色边界、冲突仲裁 |

**评估**：长期任务成功率、用户满意度、记忆准确率、主动建议 precision、隐私事件数。

**模块**：`companion_agent.py`（用户 profile、共享记忆、主动建议、同意/删除）。

### 4.11 知识补充：哲学、逻辑、元认知与自主学习

工程模块之外，Agent 的可靠性依赖四层基础：

| 主题 | 关键问题 | 对应模块 |
|------|----------|----------|
| 哲学/认识论 | 什么算知识？证据够不够？ | `memory_to_knowledge.py`、`knowledge.py` |
| 逻辑学 | 推理是否有效？有无反例？ | `cot.py`、规则校验 |
| 元认知 | 我有多确信？何时该停/拒答？ | `policy_agent.py`、`agent_eval.py` |
| 自主学习 | 如何自生成任务并安全入库？ | `memory_store.py`、回归测试 |

- 阅读与练习：[docs/knowledge-foundations.md](../docs/knowledge-foundations.md)
- 落地要求：每条知识带 `provenance`、`confidence`、`version`；新知识必须过验证门禁与回归测试。

---

## 5. 计划运行方式

```bash
cd step22

# 4.1 从 0：mock 工具跑通循环
python agent_core.py --task "查北京天气并计算 23*17" --max-steps 4

# 4.2 基于 π：生成数据 + LoRA SFT
python tool_data.py --out data/agent_train.jsonl
python tool_sft.py --base ../step13/checkpoints/dpo.pt --device cuda --max-steps 300
python policy_agent.py --query "北京今天天气如何？" --checkpoint checkpoints/agent_lora.pt

# 4.3 Agent 之上：嵌套 Agent
python agent_compose.py --mode planner-executor --task "检索 DPO 的定义并用一句话解释"

# 4.4–4.7 记忆与知识
python memory_store.py --init data/memory.db
python memory_to_knowledge.py --trajectories data/trajectories.jsonl --out data/knowledge.jsonl
python cot.py --dataset data/multi_step.jsonl --samples 5
python knowledge_use.py --query "DPO 的 beta 作用" --top-k 3

# 4.8 记忆管理：巩固/衰减/遗忘/权限
python memory_manager.py --db data/memory.db --consolidate --decay --max-items 1000

# 4.9 持续开发：反馈入库 + 门禁 + 回滚
python continuous_dev.py --feedback data/feedback.jsonl --gate --version v2
python continuous_dev.py --rollback v1

# 4.10 伴生/共生 Agent
python companion_agent.py --user demo --task "根据我的偏好安排明天的学习"

# 评估
python agent_eval.py --dataset data/agent_eval.jsonl --out results/agent_eval.json
```

---

## 6. 验收标准

| 维度 | 指标 |
|------|------|
| 从 0 Agent | mock 工具 2 步任务成功；循环/停止条件单测通过 |
| π Agent | 工具名 > 90%；参数 exact match > 80% |
| 嵌套 Agent | 3 步任务成功；深度/预算限制生效 |
| 记忆 | 重复问题命中率；过期/冲突处理正确 |
| 记忆→知识 | 抽取精确率抽检；provenance 完整 |
| 思维链 | 多步任务成功率相对无 CoT 提升 |
| 知识使用 | 注入后答案准确率提升；引用可追溯 |
| 记忆管理 | 巩固/衰减/删除/权限/迁移测试通过 |
| 持续开发 | 版本注册、门禁拒绝、灰度回滚可复现 |
| 伴生/共生 | 主动建议 precision 可量化；用户删除记忆后不再被检索 |
| 工程 | 所有入口 `--help`；CPU mock smoke；GPU SFT 可跑 |

---

## 7. 测试计划

- ReAct 循环：正常、解析失败、工具异常、超预算
- JSON 解析：合法/缺参/多参/非法工具名
- Agent-as-Tool：嵌套调用与深度限制
- 记忆：写入/检索/去重/TTL/冲突
- 记忆→知识：抽取 schema、冲突消解
- CoT：self-consistency 投票、验证器
- 知识使用：检索注入、引用校验
- 记忆管理：巩固/衰减/TTL/删除/权限/迁移
- 持续开发：版本注册、门禁拒绝、回滚
- 伴生/共生：同意/删除记忆、主动建议阈值
- 评估指标在合成轨迹上的正确性

---

## 8. 风险与局限

- 小模型生成合法 JSON 能力弱，需要模板/受限解码兜底
- 多 Agent 容易递归/放大错误，必须设置深度、步数、预算
- 记忆写入噪声会污染知识库，需要验证与人工抽检
- CoT 的增益在小模型上可能不稳定，需报告置信区间
- 工具执行需沙箱，避免真实副作用
- 记忆巩固可能把一次性噪声放大为长期偏好，需要验证与回滚
- 持续发布存在回归风险，必须有固定回归集与灰度
- 伴生 Agent 涉及隐私、依赖与操纵风险，必须有同意/删除/退出机制

---

## 9. DoD

- [ ] 所有入口 `--help` 正常
- [ ] CPU mock 工具 smoke 通过；GPU SFT 命令可用
- [ ] 产出 `results/agent_eval.json`、`data/knowledge.jsonl`
- [ ] 教程覆盖 22.1–22.11 全部模块
- [ ] `tests/test_step22_agent.py` 通过
- [ ] 根 `README.md` / `AGENTS.md` 登记
