# #23 在线学习预注册：反馈 → 候选对象 → 门禁 → promote/reject → 回滚

> 在跑实验**之前**写死候选空间、任务集、门禁与停止条件；跑完只填结果，不改判据。
> 范围：非参数化知识对象版本演化（不动模型权重、不跑 GPU、不模拟线上流量/灰度）。

## 1. 目标与假设

验证 Step 27 知识对象的在线更新闭环：

- **H1（门禁）**：从在线反馈合成的有效候选版本，在固定留出评测集上显著优于当前版本
  （paired block bootstrap 95% CI 下界 > 0），且 12 道回归守护题零回归 → promote；
- **H2（拒绝）**：由误导反馈合成、会造成回归的候选版本被门禁拒绝，`current` 不变；
- **H3（回滚与审计）**：对已 promote 版本执行 rollback 可恢复到历史版本，事件日志可重放，
  重复 rollback 幂等。

## 2. 初始对象与表达式空间

- 对象名：`score_formula`；入参 `(a, b, c)` 均为 number，输出 `value: number`；
  执行工具仅 `calc`；verifier 必填（本对象用 `{s0.value}+0` 验证输出为数值）。
- **初始 current**：`v1.0.0`，表达式 `({a}*{b})+{c}`。
- **候选生成（有界确定性规则合成）**：
  - 语法空间：`{a},{b},{c}` 各恰好使用一次；两个二元运算 `+,-,*`；两种二元树形
    `((x op y) op z)` 与 `(x op (y op z))`；按变量排列与运算符全枚举、去重；
  - 对全部反馈样本计算绑定值，筛选与全部 `expected` 完全相等的表达式；
  - 多个等价/匹配时取规范化字符串字典序最小；无匹配返回 `no_candidate`；
  - 不调用 LLM、无网络、固定确定性。
- 候选对象 JSON 由生成的表达式构造：`steps=[{"tool":"calc","args":{"expression":expr}}]`，
  `requires=["calc"]`，签名与 verifier 必填。

## 3. 固定任务集

- **留出评测集（40 题）**：按 `i=0,1,2,...` 顺序取
  `a=2+(i % 5), b=2+((3*i) % 7), c=2+((5*i) % 5)`，
  跳过满足 `a*b+c == (a+b)*c` 的输入，直到凑满 40 题；期望值 `(a+b)*c`。
- **回归守护集（12 题）**：`a=1, c=1, b=2..13`，期望 `b+1`。
  这 12 题是旧对象 `v1.0.0` 已能答对的边界情况，用于检测灾难性遗忘。
- 任务成功定义：`registry.call(obj, inputs, tool_runtime)` 返回 `ok=True` 且
  `output["value"]` 与期望相等（容差 `1e-9`）。

## 4. 三轮固定流程（单次运行）

1. **Round 1（合成有效候选并 promote）**
   - 反馈样本（固定 4 条，真实公式 `(a+b)*c`）：
     `(a,b,c)->expected` = `(2,3,4)->20`、`(4,5,2)->18`、`(3,2,5)->25`、`(5,4,3)->27`；
   - 合成候选 `v1.1.0`；评测当前 `v1.0.0` 与候选在 40 题 + 12 题上的通过向量；
   - 门禁通过则 promote，`current = v1.1.0`；否则记录失败并停止后续轮次。
2. **Round 2（拒绝坏候选）**
   - 反馈样本（固定 4 条，目标错误公式 `a*b-c`）：
     `(2,3,2)->4`、`(4,5,3)->17`、`(3,4,2)->10`、`(5,2,4)->6`；合成候选 `v1.2.0`；
   - 与当前 `v1.1.0` 比较；门禁预期因回归被拒绝，`current` 保持 `v1.1.0`。
3. **Round 3（回滚 & 重放）**
   - 对已 promote 的 `v1.1.0` 执行 `rollback("1.0.0")`，检查 `current == "1.0.0"`；
   - 再次 rollback 同一目标验证幂等（无新事件、`changed=False`）；
   - 从 `events.jsonl` 重建新实例，验证 `current`、事件条数与状态一致。

## 5. 门禁判据

对 40 题逐题 `delta_i = ok_candidate_i - ok_current_i`：

- `delta_mean` 与 2000 次 paired bootstrap 95% CI（`bootstrap(a=base_ok, b=cand_ok)`）；
- 回归守护：`regressions = count(base_guard_i == 1 and cand_guard_i == 0)`；
- **promote 条件**：`ci_low > 0` 且 `regressions == 0`；
- 拒绝原因优先级：`regressions > 0` → `regression`；否则 `ci_low <= 0` → `no_significant_gain`；
- 任何拒绝都不改变 `current`，不删除候选记录。

## 6. 状态机与事件日志

- 持久化根目录：实验用 `/tmp/opencode/online_learning`（每次运行前清空）；对象 JSON 写入 `objects/`；
- `state.json` 是事件日志的物化缓存；`events.jsonl` 追加式记录：
  `register` / `gate` / `promote` / `reject` / `rollback`；
- 重启时若存在 `events.jsonl`，从日志完整重放重建状态；
- rollback 只允许回到**曾 promoted** 的版本；回到当前版本幂等 no-op；未知/未提升版本报错；
- 历史事件只追加不改写。

## 7. 停止条件与产物

- 单次运行固定脚本；不追加题目、不调任务/阈值/候选空间；
- 预期 3 轮全部完成；若 Round 1 未通过则停止并如实记录；
- 产物：`step27/results/online.json`、`step27/online_update.py`、`step27/eval_online.py`；
- 测试：`tests/test_step27_online.py` 覆盖 promote、reject、零回归、幂等 rollback、
  事件重放、候选合成、重启恢复；
- 结论写入 `docs/research/RESEARCH_LOG.md`，术语写入 `GLOSSARY.md`。

## 8. 已知局限（事先声明）

- 合成任务与有界表达式空间只验证版本治理机制，不代表真实模型在线学习效果；
- 不包含权重更新、灰度流量、漂移检测或外部服务；
- 反馈质量是门禁能挡住坏候选的前提；若反馈长期偏移，仍需独立监控（超出本实验范围）。

---

## 结果（2026-12-19，CPU，单次运行）

结果文件：`step27/results/online.json`；**verdict = confirmed**（6 项检查全 True）。

| 轮次 | 候选/事件 | 门禁与结果 |
|---|---|---|
| Round 1 | 反馈 4 条诱导候选 `v1.1.0`；4 个等价表达式匹配，规范化最小 `(({a}+{b})*{c})` | 40 题留出评测：base 0.000 → candidate 1.000，Δ=+1.000，95% CI [1.000, 1.000]；12 题守护 base 12/12 → candidate 12/12，回归 0；`accepted` → promote，current=`1.1.0`（事件 4） |
| Round 2 | 坏反馈 4 条诱导候选 `v1.2.0`；2 个等价表达式匹配，选定 `(({a}*{b})-{c})` | 对当前 `1.1.0`：base 1.000 → candidate 0.100，Δ=−0.900，CI [−0.975, −0.800]；守护 12/12 → 0/12，回归 12；拒绝原因 `regression`，current 保持 `1.1.0`（事件 7） |
| Round 3 | `rollback("1.0.0")` | changed=true，current=`1.0.0`，事件 8；重复 rollback 返回 changed=false 且无新事件；从 `events.jsonl` 重放新实例，state/current/event_count 完全一致 |

- 事件序列：`register, register, gate, promote, register, gate, reject, rollback`；
- 未修改模型权重（`mutated_model_weights: false`）；未使用网络/LLM API；
- 测试 `tests/test_step27_online.py` 6 项通过（候选合成、promote、regression 拒绝、无增益拒绝、
  rollback 幂等、state.json 删除后重放）。

## 结果解释与边界

- 本轮验证的是**版本治理闭环**（反馈→候选→门禁→提升/拒绝→回滚）与审计事件重放；
- 40 题 base 0.0/candidate 1.0 与 Round 2 的 0.1 是脚本构造的合成任务结果，不是真实任务上的效应量；
- 4/2 个匹配表达式来自变量排列/树形的等价写法（同一函数），取字典序最小以确定性选择；
- 反馈质量决定上限：本轮 Round 2 说明错误反馈会被回归门禁挡住；不包含权重在线更新、
  灰度流量、漂移监控（边界见第 8 节）。
