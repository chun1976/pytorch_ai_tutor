# Step 22：Agent（工具调用）

> **状态**：📝 规划中（尚未实现）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 22
> **依赖**：Step 13/14 的 SFT/DPO 模型；Step 17 的服务；Step 21 的 RAG 可作为工具
> **运行设备**：训练/推理建议云端 GPU（≥8GB）
> **目标**：从零实现 function calling 数据、工具 schema、调用循环、错误恢复与评测。

---

## 1. 为什么单独成章

RAG 解决「查资料」，Agent 解决「采取行动」：

- 多步工具调用（天气 → 计算 → 汇总）
- 工具报错后的重试/换工具
- 何时停止、何时向用户追问
- 如何评估「任务完成」而不是「单轮回答」

---

## 2. 学习目标

1. 设计可被模型理解的工具 schema
2. 构造 function calling 训练数据（含负样本/错误调用）
3. 实现「解析 → 执行 → 回填 → 继续」的循环
4. 把 Step 21 的 RAG 封装成工具
5. 评估工具调用准确率与多步任务成功率

---

## 3. 交付物

```
step22/
├── tool_schema.py     # 工具定义（weather/calculator/search_rag）
├── tool_data.py       # 训练/评测数据构造（正/负样本）
├── tool_sft.py        # LoRA/全参 SFT，复用 step13 栈
├── tool_loop.py       # 调用循环：解析、执行、回填、停止条件
├── agent_eval.py      # 工具准确率 / 多步成功率 / 错误恢复
├── requirements.txt
├── step-22-agent.md
└── tests/test_step22_agent.py
```

---

## 4. 实现要点

1. **Schema**：JSON schema + 自然语言描述；参数类型、必填、枚举。
2. **数据**：从模板生成「问题 → tool_call 参数」；混入错误调用作为负样本。
3. **SFT**：复用 Step 13 的模型与 tokenizer；只训练 LoRA，保持可训练比例 < 5%。
4. **循环**：
   - 模型输出 tool_call → 解析 JSON
   - 执行工具（本地函数/RAG 检索）
   - 把结果回填到上下文
   - 达到 max_steps 或模型输出 final answer 时停止
5. **错误恢复**：工具抛错时回填错误信息，允许重试或换工具。
6. **评估**：工具名/参数 exact match；多步任务用规则脚本判定；记录失败轨迹。

---

## 5. 计划运行方式

```bash
cd step22
python tool_data.py --out data/agent_train.jsonl
python tool_sft.py --base ../step13/checkpoints/dpo.pt --device cuda --max-steps 300
python tool_loop.py --query "北京今天天气如何？顺便算一下 23*17" --max-steps 4
python agent_eval.py --dataset data/agent_eval.jsonl --device cuda
```

---

## 6. 验收标准

| 指标 | 目标 |
|------|------|
| 工具名准确率 | > 90% |
| 参数 exact match | > 80% |
| 多步任务成功率 | 可量化，且高于 no-tool 基线 |
| 错误恢复 | 工具报错后能重试/换工具 |
| RAG-as-tool | 能调用 Step 21 的检索工具并引用 |

---

## 7. 测试计划

- schema 序列化/反序列化
- tool_call JSON 解析（正常/畸形/缺参）
- 循环停止条件与 max_steps
- 工具报错后的恢复路径
- 评估指标在合成轨迹上的正确性

---

## 8. 风险与局限

- 小模型生成合法 JSON 的能力弱，需要约束解码或模板兜底
- 多步任务评测依赖规则，覆盖有限
- 工具执行需要沙箱，避免真实副作用
- 训练数据模板化会带来过拟合，需留出真实改写测试

---

## 9. DoD

- [ ] 所有入口 `--help` 正常
- [ ] CPU 可跑 `tool_loop` 的 mock 工具 smoke
- [ ] 产出 `results/agent_eval.json`
- [ ] 教程覆盖 schema、数据、循环、评估、错误恢复
- [ ] `tests/test_step22_agent.py` 通过
- [ ] 根 `README.md` / `AGENTS.md` 登记
