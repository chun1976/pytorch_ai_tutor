# Google：ADK 的分层状态与 Agent 间协议

抓取日期：2026-12-07。主源：ADK 文档与仓库、Cloud "Agent Runtime / Memory Bank" 文档、
A2A 规范。部分版本号与定价来自二手来源（等级 C）。

## 1. 五层概念（等级 A）

| 概念 | 生命周期 | 说明 |
|---|---|---|
| Session | 一次对话/执行上下文 | 可持久化到数据库；内存实现重启即丢 |
| State | 会话内的键值 | 前缀 `user:` / `app:` / `temp:`；`temp:` 调用后丢弃 |
| Memory | 跨会话 | Memory Bank（托管）或自建服务 |
| Artifacts | 文件/二进制 | 报告、图片、音频等 |
| Events | 会话事件流 | 工具调用与结果 |

这套划分与我们 Step 26 的四层（working / session / durable / artifact）几乎一一对应，
差别是 Google 的 `State` 带**作用域前缀**，这点值得直接借用。

## 2. 协议：MCP 与 A2A 分工（等级 A/B）

- **MCP**：单个 Agent ↔ 工具/数据源。
- **A2A**：Agent ↔ Agent，`/.well-known/agent.json` 暴露 AgentCard（能力、鉴权、技能），
  任务有状态与取消语义。规范已交由 Linux Foundation 治理（等级 B）。

## 3. 对课程的含义

- Step 26 采用 `user:/app:/temp:` 的作用域语义（本地文件实现，不依赖云）。
- Step 28 实现 **A2A 子集**：AgentCard + 任务状态（submitted/working/completed/canceled）+ 取消，
  不追求协议完整性，重点是"跨进程任务边界"。
- Memory Bank 是托管服务，课程只做语义对照，不做集成。

## 4. 注意

- 版本（ADK 1.0 GA、A2A 组织数量）与定价来自二手来源，可能过期；实现不依赖这些数字。

## 5. 参考

- ADK 文档：<https://google.github.io/adk-docs/>
- A2A 规范：<https://a2a-protocol.org/>
- Memory Bank：<https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/memory-bank/overview>
