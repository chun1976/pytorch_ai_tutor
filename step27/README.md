# Step 27：知识对象 —— 可版本化、可调用的思维链

**一句话**：知识不只是权重或文档，还可以是把"过程"参数化后的**可调用单元**（像 DLL，但不是二进制）。

## 文件

| 文件 | 作用 |
|---|---|
| `registry.py` | 加载/解析知识对象、semver 解析与版本钉住、执行与 verifier |
| `objects/*.json` | 知识对象示例（同一 name 的两个版本） |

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
python -m pytest ../tests/test_step27_registry.py -q
```

## 状态（见 `docs/agent/knowledge-object-spec.md`）

- ✅ 思维链为形式、可调用、可验证
- ⏳ 可共享（export/import + 内容哈希）未实现
- ⏳ 小设备执行预算（p95 / 峰值内存）未测

## 与 Step 26 的关系

Step 26 存的是**陈述性知识**（事实、偏好）；Step 27 存的是**程序性知识**（步骤可执行）。
两者都要求 `reason`/`verifier`，都不允许"没有依据就入库"。
