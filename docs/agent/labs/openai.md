# OpenAI：Agents SDK 的会话与记忆

抓取日期：2026-12-07。主源：`openai/openai-agents-python` 仓库 `docs/sessions/`、官方 Agents 文档、
二手解读仅用于确认版本号（等级 C）。

## 1. Sessions 是"会话历史"，不是"用户记忆"（等级 A/B）

- SDK 内置 `Session`：每次 run 前自动读取历史并前置，run 后把用户输入、助手回复、工具调用与结果写回。
- 后端可选：`SQLiteSession`、`SQLAlchemySession`、`RedisSession`、`OpenAIConversationsSession`；
  `EncryptedSession` 提供加密与 TTL；`OpenAIResponsesCompactionSession` 做压缩。
- 与服务器托管状态**互斥**：同一次 run 不能既传 `session` 又传 `previous_response_id`/`conversation_id`，
  官方给出的理由是会重复上下文。

**关键一句（我们据此设计）**：session 只解决"同一对话的连续性"，
它既不是用户事实库，也不做认证与授权。

## 2. Sandbox agent 的"经验"写文件（等级 B）

Sandbox agent 提供 Memory 能力，把跨 run 的经验写入工作区文件——与 Anthropic 的文件式记忆方向一致。

## 3. 对课程的含义

- Step 26 **不实现** OpenAI 的 session 后端，只把它作为"会话 ≠ 记忆"的对照证据。
- 我们的四层模型里，"会话状态"这一层与 OpenAI 的 Session 语义对齐；
  "持久记忆"必须单独实现（作用域、证据、取代、遗忘），因为 SDK 明确不做这件事。

## 4. 参考

- Sessions 文档：<https://github.com/openai/openai-agents-python/blob/main/docs/sessions/index.md>
- Agents SDK（MIT）：<https://github.com/openai/openai-agents-python>
