# Anthropic：记忆、上下文与工具

抓取日期：2026-12-07。主源：`platform.claude.com/docs`（memory tool、context editing、compaction）、
`anthropic.com/research/managed-agents`、官方 cookbook。

## 1. 三个机制，职责不同（等级 A）

| 机制 | 作用域 | 做什么 | 状态（文档所述） |
|---|---|---|---|
| memory tool | 跨会话 | 把必须存活的事实写入文件，由应用持有存储 | GA |
| context editing | 单会话 | 清除旧的工具结果等 stale 内容 | beta（需 header） |
| compaction | 单会话 | 服务端把较早的对话摘要化，默认阈值 150K，最小 50K | beta |

组合方式（文档原话大意）：**"存下必须存活的，摘要出要点，清掉已消费的"**——
memory 与 compaction 是搭配关系，不是二选一。

## 2. 对课程的含义

- 我们的 Step 26 采用**文件式持久记忆**：可 diff、可审计、零外部依赖，指标能落到"写入/取代/遗忘"。
- 压缩与清工具结果不自己造轮子，但要在 `policy.py` 里体现：**摘要后仍需存活的条目必须先进 memory**。
- 多会话软件开发的官方模式是"初始化会话先建 memory 文件（进度日志、功能清单）"，
  这与我们 Step 22 `memory_to_knowledge` 的"证据计数 + 晋升"可以对齐。

## 3. 注意

- 具体 header 名、SDK 版本变更（如 `compaction_control` 的弃用）来自二手来源（等级 C），
  实现时不依赖这些细节，只依赖"三机制分离"这一结构事实。

## 4. 参考

- Memory tool: <https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool>
- Context engineering cookbook:
  <https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools>
- Managed agents: <https://www.anthropic.com/research/managed-agents>
