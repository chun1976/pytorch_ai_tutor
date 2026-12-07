# 厂商事实基线（Anthropic / OpenAI / Google）

用途：课程里关于"记忆、上下文、Agent"的判断必须有出处，且能追溯到我抓取的那一版文档。
规则：

- 每条结论标注**证据等级**：`A` 官方文档/规范原文；`B` 官方博客/开源仓库代码；`C` 二手解读（仅作线索）。
- 标注**抓取日期**；厂商文档会改版，季度复核一次。
- 只记录"我们据此做什么"，不转述营销话术。

| 主题 | Anthropic | OpenAI | Google |
|---|---|---|---|
| 持久记忆归属 | 应用侧文件（memory tool） | 客户端 session 存储 / Conversations API | 托管 Memory Bank |
| 会话压缩 | 服务端 compaction + 客户端清工具结果 | Compaction session 包装 | 长上下文 + context caching |
| 分层 | memory / compaction / tool clearing 三件事分开 | session ≠ 用户事实 | Session / State / Memory / Artifacts |
| 跨 Agent | — | handoff 共享会话 | A2A（AgentCard + 任务状态） |
| 我们的取舍 | 主实现骨架（可 diff、可审计） | 仅对照（文档级） | 作用域语义 + 多 Agent 协议 |

明细见 `anthropic.md`、`openai.md`、`google.md`。
