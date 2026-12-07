# Step 25：工具协议与调用可靠性

**一句话**：工具不是"函数集合"，是**契约 + 错误分类 + 幂等**。

## 文件

| 文件 | 作用 |
|---|---|
| `tool_schema.py` | 4 个工具的参数契约（JSON Schema）、校验与规范化 |
| `tool_runtime.py` | 调用运行时：错误分类、一次重试、幂等缓存、超时判定 |
| `eval_tools.py` | 20 个脚本任务，输出 `results/tools.json` |
| `kb/` | 工具工作区（`read_file` 只能读这里） |

## 运行

```bash
cd step25
python eval_tools.py                                   # 有 schema 校验
python eval_tools.py --no-validate --out results/tools_no_schema.json
```

## 实测（本机 CPU，20 任务）

| 配置 | 完成率 | 95% CI | schema 违规 | p95 |
|---|---|---|---|---|
| 有 schema 校验 | **1.00** | 0.84–1.00 | 0 | 0.9 ms |
| 无校验（对照） | 0.95 | 0.76–0.99 | 1（internal） | 0.1 ms |

对照组的差异来自 `top_k="3"` 这类**类型错误**：没有 schema 时，它绕过校验直达实现并抛
`TypeError`，被归为 `internal`；有 schema 时在入口就返回 `invalid_arguments` 并给出字段路径。

## 错误分类（封闭集合）

```
invalid_arguments | timeout | not_found | unavailable | internal
```

新增字符串 = 新增失败模式，需要在文档里论证，不允许在调用点随手加。

## 失败边界（有测试覆盖）

- 瞬时错误（`unavailable`/`timeout`）**只重试一次**，第二次失败即返回；
- 参数缺失/类型错/多余字段 → `invalid_arguments`，带字段路径；
- `read_file` 的 `../` 被拒绝，工作区外的路径一律 `invalid_arguments`；
- `calc` 只接受数字与四则运算 AST，`__import__` 一类直接拒绝；
- 同一 `idempotency_key` 重放返回缓存，`meta.cached=true`。

## 与厂商语义的关系

- 工具描述与校验共用**同一份契约**（`schema_for_prompt()`），避免"给模型看的"和"实际校验的"漂移；
- 错误分类是 MCP 之外的自定义子集：MCP 管传输与发现，这里管**失败语义**（`docs/agent/labs/anthropic.md`）。
