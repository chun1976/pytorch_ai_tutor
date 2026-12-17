# Step 25：工具协议与调用可靠性

**一句话**：工具不是"函数集合"，是**契约 + 错误分类 + 幂等**。

## 文件

| 文件 | 作用 |
|---|---|
| `tool_schema.py` | 4 个工具的参数契约（JSON Schema）、校验与规范化 |
| `tool_runtime.py` | 调用运行时：错误分类、一次重试、幂等缓存、超时判定 |
| `eval_tools.py` | 50 个脚本任务，输出 `results/tools.json` |
| `kb/` | 工具工作区（`read_file` 只能读这里） |

## 运行

```bash
cd step25
python eval_tools.py                                   # 有 schema 校验
python eval_tools.py --no-validate --out results/tools_no_schema.json
```

## 实测（本机 CPU，50 任务；E3 扩样）

| 配置 | 完成率 | 95% CI | schema 合规 | internal 错误 | p95 |
|---|---|---|---|---|---|
| 有 schema 校验 | **1.00** | 0.929–1.00 | 1.00 | 0 | 1.2 ms |
| 无校验（对照） | 0.72 | 0.583–0.825 | 0.82 | 9 | 0.1 ms |

前 20 题保持不变，新增 30 题补齐 4 个工具的合法边界与拒绝路径（长度上下限、`top_k`
越界/非整数、缺字段、多余字段、路径穿越/非法字符、非字符串参数、除零、代码注入等）。
扩样后两组 95% CI 不再重叠：无校验时 `top_k="3"`、`expression=123`、`path=123`、
`city=123` 等类型错误绕过入口校验直达实现，抛 `TypeError`/`AttributeError` 被归为
`internal`；有校验时全部在入口返回 `invalid_arguments` 并给出字段路径。
`calc` 的除零/溢出也归到 `invalid_arguments`（不再是 `internal`）。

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
