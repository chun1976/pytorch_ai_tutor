# Step 22 教程：从零构建 Agent，再到记忆与知识

> 配套代码：`step22/`　｜　结果：`results/agent_eval*.json`
> 前置：Step 21（检索）、Step 17（服务）；本机 CPU + 可选的 OpenAI 兼容模型

Agent 不是"把工具塞进 prompt"。真正决定成败的是四件事：**循环的契约、工具的边界、记忆的语义、
知识的可信度**。本章逐件实现，并把每一步的失败模式写出来。

---

## 1. 循环：只有两种动作

```json
{"thought": "...", "tool": "calculator", "args": {"expression": "(12+8)*3"}}
{"thought": "...", "final": "60"}
```

策略只输出这两种之一。循环负责：校验 JSON → 校验工具名/参数 → 执行 → 把 observation 写回历史；
遇到错误就回填错误并重试，连续失败则熔断。

```python
state = ReActLoop(policy, registry, max_steps=6).run(task)
```

三个设计点：

1. **动作是数据，不是代码**：策略不能"顺手"调用任意函数；工具名必须在注册表里，参数必须符合 schema。
2. **错误是观察的一部分**：工具抛错不应让循环崩溃，而是作为下一条 observation，让策略有机会纠正。
3. **停止条件是显式的**：`final` / `max_steps` / 连续错误，三者都要有，缺一个就会出现"永远转圈"的 Agent。

---

## 2. 工具：边界与参数归一化

计算器用 AST 白名单实现，拒绝名字、属性访问、函数调用：

```python
calculator("(12+8)*3")        # "60"
calculator("__import__('os')")  # ValueError
```

真实运行里踩到的坑：Qwen3-8B 调用 `weather(city="北京")`，而 mock 工具只认 `beijing`，
工具返回"没有数据"，模型于是诚实地失败。修复不是改模型，而是**在工具边界做归一化**（中英文别名）。

> 结论：工具的参数归一化、错误文案、超时，都是 Agent 行为的一部分；"模型不行"经常是工具没设计好。

---

## 3. 记忆：借 hindsight 的语义，不借它的实现

记忆服务里有三个容易混淆的概念，hindsight 的 GLOSSARY 把它们拆得很清楚：

- **TransportSession**：MCP 连接作用域，进程内，不持久化；
- **MemorySession**：归属 + 生命周期（tenant/agent/status），**不包含**对话内容；
- **Memory**：一条被持久化的内容，session 关闭也不删除。

本章的 `memory.py` 对齐后两者：

| 契约 | 本实现 |
|------|--------|
| 三类：DIRECTIVE / FACT / EPISODE | 同名 |
| `MemoryContext{directives,facts,episodes,usage_hint,budget}` | 同结构 |
| budget 按**字符**计、分 section 统计 | `budget.by_section` 单位是字符 |
| `usage_hint` 固定串、不参与排序 | `USAGE_HINT` 常量 |
| `used==0 ∧ candidates>0` ⇒ 无效预算 | `InvalidBudget` |
| provenance + confidence | 每条记忆带 provenance，事实带 sources |

在此基础上补了两件服务里没有的事：

1. **去重但计数**：同一条内容重复写入只保留一行，`support += 1`。没有这个计数，"知识晋升"会把
   重复的同一句话当成两条独立证据。
2. **衰减与遗忘**：`strength *= exp(-Δt/half_life)`，低于阈值删除；DIRECTIVE 不衰减。

字符预算而不是 token 预算，是为了让实现与模型无关；换 tokenizer 不会改变记忆层的行为。

---

## 4. 记忆 → 知识：证据、置信度、冲突

规则抽取（正则，够用且可解释）：

```
"X 是/为/= Y"        → (X, is, Y)
"calculator(E) = N"  → (E, equals, N)
```

晋升条件：

- 支持度 `support ≥ min_support`（默认 2）；
- 置信度 `min(0.95, 0.5 + 0.1·support)`；
- 冲突：同一 `(subject, predicate)` 出现不同 object 时，**只有新置信度比旧的高出 margin（0.1）**
  才取代，否则记为 `conflict_rejected`，旧事实保留。

实测：`beta=0.1`（support 2）晋升为 0.7；`beta=0.5`（support 2，同为 0.7）被拒绝，
冲突记录保留可追溯。**沉默覆盖是最危险的知识库行为**，这里用显式规则挡住。

---

## 5. CoT 与 self-consistency：一致率 ≠ 正确率

`cot.py` 只做两件事：多数投票、报告一致率。

```python
self_consistency(solve, task, samples=5)
# {"answer": "42", "votes": 3, "agreement": 0.6}
```

一致率低说明"模型自己都不确定"，但一致率高也可能是同样的错误被重复了 5 次。
所以一致率只能当**信号**，不能当正确性证明；真正的门禁仍然是评测集。

---

## 6. 策略：为什么不用本地 π

Step 12/13 的模型是 char-level、训练几十到几百步；Step 16 的评测里 EM≈0。
让它输出严格的 JSON 工具调用，结果只会是"解析失败 → 重试 → 熔断"，测到的是模型能力不足，
不是 Agent 设计。因此本章：

- **离线**：`ScriptedPolicy` 提供确定性动作序列，测循环、工具、错误恢复；
- **真实**：`SiliconFlowPolicy` 走 OpenAI 兼容接口（`Qwen/Qwen3-8B`，免费），
  实现 JSON 约束、解析、校验、把解析错误回填后重试。

一个真实细节：Qwen3 会在 `reasoning_content` 里输出思考，`content` 才是动作。
适配器只解析 `content`，否则 JSON 提取会被思考文本里的花括号干扰。

解析层还吸收了三种真实模型常见的"不听话"写法：

- 单引号 JSON（`{'final': 'x'}`）→ 兜底替换；
- 工具调用别名（`action` / `tool_call`，`name` / `args` / `arguments`）；
- 代码围栏与前后废话 → 只截取第一个平衡的 `{...}`。

`python policy_llm.py --offline "北京天气如何"` 可以在无 Key、无网络的情况下
把"生成 → 解析 → 校验 → 执行 → 收尾"整条路径走一遍；它用的是规则生成器，不是模型，
所以只证明管线，不证明模型能力。

---

## 7. 组合、持续开发、伴生

- **Agent-as-Tool**：子 Agent 被包装成一个工具，父 Agent 只看到字符串结果——层级越深，
  错误越容易被吞掉，所以子 Agent 的 trajectory 要单独留档。
- **Planner-Executor**：先规划子任务，再逐个执行；本章只保证"顺序 + 上限"，没有做动态重规划。
- **版本门禁**：候选版本必须在指标上超过当前版本 `min_delta` 才晋升；回滚保留历史。
- **伴生**：只做"profile + 建议 + 同意门"。Agent 可以主动提议，但**改变用户状态必须显式同意**；
  没有这个门，"主动性"就是风险。

---

## 8. 结果

| 实验 | 结果 |
|------|------|
| 脚本套件（4 任务） | 4/4 |
| 记忆消融 | 注入 ✅ / 不注入 ❌ |
| 知识晋升 | 1 条晋升、1 条冲突拒绝 |
| Qwen3-8B（2 任务） | 2/2，4 次调用、0 重试、29.6s |

真实模型第一次跑是 1/2：天气工具没做中文别名。修复工具后 2/2。
这条失败比成功更有教学价值：**Agent 的可靠性经常死在工具边界上**。

---

## 9. 复现

```bash
cd step22
export CUDA_VISIBLE_DEVICES=""
python agent_eval.py                    # 离线
export SILICONFLOW_API_KEY=sk-...
python agent_eval.py --llm --llm-tasks 2
pytest ../tests/test_step22_agent.py -q
```

---

## 10. 思考题

1. **循环契约**：如果把 `final` 改成"模型说完成就算完成"，会出现什么失败模式？
   需要补哪个字段才能防住？
2. **记忆预算**：字符预算换成 token 预算，会改变哪些行为？跨模型迁移时哪个更稳？
3. **支持度**：`support` 按"写入次数"计数，如果同一句话被同一个会话重复 100 次，算 100 条证据吗？
   应该怎么防刷？
4. **冲突**：margin 设为 0.1 时，`0.7 vs 0.8` 会被拒绝；这个阈值在什么场景下应该调大/调小？
5. **CoT**：一致率 100% 但答案是错的，可能是哪三类原因？如何用外部验证器区分？
6. **伴生**：如果用户连续忽略建议，Agent 应该降低主动频率还是改变建议内容？两者怎么评测？
