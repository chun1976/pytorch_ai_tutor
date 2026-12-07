# 知识对象：版本化、可调用、非二进制

知识若只以权重存在，就无法在别处复用；若只以文档存在，就无法执行。
课程采用"知识对象"：参数化的思维链（步骤 + 工具 + verifier），带 semver 与签名，
可被反复调用，失败不外溢。形态是 JSON，不是 exe/dll 二进制——避免任意代码执行。

## Considered Options

- **只存文档/RAG 片段**：可检索不可执行，无法验证正确性。
- **存 Python 脚本**：可执行但无法约束副作用与依赖，教学场景风险高。
- **JSON 步骤 + 注册工具 + verifier（采用）**：可审计、可版本化、可在小设备解释执行。

## Consequences

- 新知识必须过 verifier 才能从 `conflict`/`candidate` 变为 `active`。
- 能力上限仍由模型与工具决定；知识对象不改变权重。
- 导出/导入与内容哈希尚未实现（见 `docs/agent/knowledge-object-spec.md` 特征 4）。
