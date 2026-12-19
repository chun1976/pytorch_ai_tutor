# Step 27：知识对象 —— 可版本化、可调用的思维链

**一句话**：知识不只是权重或文档，还可以是把"过程"参数化后的**可调用单元**（像 DLL，但不是二进制）。

## 文件

| 文件 | 作用 |
|---|---|
| `registry.py` | 加载/解析知识对象、semver 解析与版本钉住、执行与 verifier |
| `objects/*.json` | 知识对象示例（同一 name 的两个版本） |
| `online_update.py` | #23 在线更新：有界候选合成、事件日志、状态机、门禁、回滚 |
| `eval_online.py` | #23 固定三轮实验（反馈→v1.1 promote→v1.2 reject→rollback） |
| `results/online.json` | #23 结果与事件摘要 |

## 对象格式

```json
{"name":"add_2_3","version":"1.1.0",
 "signature":{"inputs":{"a":"number","b":"number"},"outputs":{"value":"number"}},
 "steps":[{"tool":"calc","args":{"expression":"{a}*1+{b}"}}],
 "verifier":{"tool":"calc","args":{"expression":"{a}+{b}"},"expect":{"value":5}},
 "requires":["calc"]}
```

## DLL 语义（每条都有测试）

| 特征 | 实现 |
|---|---|
| 签名 | `signature.inputs/outputs` 必填 |
| 版本 | semver 必填；`resolve(name, "^1.0.0")` 取最高兼容版本 |
| 加载 | `Registry(dir)` 扫描 JSON，不执行任意代码 |
| 可重复调用 | 同一输入重复调用结果一致；工具层有幂等缓存 |
| 失败隔离 | 缺变量/工具错/verifier 拒绝都返回 `ok:false`，不抛异常 |

## 运行

```bash
cd step27
python -c "from registry import Registry; print(Registry('objects').resolve('add_2_3').version)"
python -m pytest ../tests/test_step27_registry.py ../tests/test_step27_online.py -q
python eval_online.py                        # #23 固定三轮（结果 → results/online.json）
```

## 状态（见 `docs/agent/knowledge-object-spec.md`）

- ✅ 思维链为形式、可调用、可验证
- ✅ 在线学习（#23）：反馈 → 有界候选合成 → 门禁（CI + 零回归守卫）→ promote/reject/rollback；
  事件日志 `events.jsonl` 可重放，详见 `docs/research/online-learning.md`
- ⏳ 可共享（export/import + 内容哈希）未实现
- ⏳ 小设备执行预算（p95 / 峰值内存）未测

## 与 Step 26 的关系

Step 26 存的是**陈述性知识**（事实、偏好）；Step 27 存的是**程序性知识**（步骤可执行）。
两者都要求 `reason`/`verifier`，都不允许"没有依据就入库"。

## #23 在线学习（2026-12-19，CPU，固定三轮）

预注册见 `docs/research/online-learning.md`。实验只做**非参数化对象版本演化**：不改模型权重、
不模拟灰度流量。

- **Round 1**：4 条反馈诱导 `v1.1.0`（`(({a}+{b})*{c})`）；40 题留出 base 0.0 → 1.0（Δ+1.0，
  CI [1,1]）；12 题回归守护 12/12 → 12/12（零回归）→ promote；
- **Round 2**：坏反馈诱导 `v1.2.0`（`(({a}*{b})-{c})`）；Δ−0.9，守护 12 题全回归 → reject
  （`regression`），current 仍 `1.1.0`；
- **Round 3**：rollback 回 `1.0.0`；重复 rollback 幂等（无新事件）；从事件日志重放状态一致。

结果 `results/online.json`：verdict **confirmed**，8 条事件（register/gate/promote/reject/rollback）；
测试 `tests/test_step27_online.py` 6 项。合成任务/有界表达式空间的结论只验证版本治理机制，
不代表真实模型在线学习效果；灰度/漂移监控属于边界外。
