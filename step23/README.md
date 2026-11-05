# Step 23：Capstone（端到端 mini-LLM）

> **状态**：📝 规划中（尚未实现）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 23
> **依赖**：Step 12–17 的核心链路 + 至少一个扩展（18/19/20/21/22）
> **运行设备**：训练在云端 GPU（≥8GB）；本地 CPU 只跑推理/报告 smoke
> **目标**：用一条命令串起「预训练 → 对齐 → 量化 → 评估 → 服务」，产出可复现实验报告。

---

## 1. 为什么需要 Capstone

前面每一步都是单点实验；Capstone 检验的是：

- 资产能否串起来（tokenizer/checkpoint/数据）
- 指标是否同口径
- 失败能否定位（哪一步坏了）
- 报告是否能让别人复现

---

## 2. 学习目标

1. 设计可编排的 pipeline（阶段化、可断点续跑）
2. 统一各阶段的结果 schema
3. 自动生成包含曲线/表格的 `report.md`
4. 在云端 GPU 上控制总时长与成本
5. 接入 RAG/Agent/长上下文等扩展

---

## 3. 交付物

```
step23/
├── pipeline.py        # 阶段编排：prepare → pretrain → sft → dpo → quant → eval → serve
├── report.py          # 汇总 results/*.json → report.md
├── configs/           # tiny / small / cloud 档位
├── requirements.txt
├── step-23-capstone.md
└── tests/test_step23_pipeline.py
```

---

## 4. 实现要点

1. **阶段化**：每个阶段有 `--stage`、独立输出、可跳过（资产存在时）。
2. **配置**：`configs/tiny.yaml` 与 `configs/cloud.yaml`；CPU 只跑 tiny 的 smoke。
3. **失败处理**：阶段失败时保留日志与中间产物，`--resume` 从断点继续。
4. **报告**：loss 曲线、量化对比、评估表、RAG/Agent 指标、运行设备与耗时。
5. **扩展**：至少接入 Step 18/19/20/21/22 之一，并在报告中单列。
6. **资源**：记录 GPU 型号、显存、总耗时、tokens/s。

---

## 5. 计划运行方式

```bash
cd step23
# 全链路（云端 GPU）
python pipeline.py --config configs/cloud.yaml --device cuda --bf16

# 只跑到量化
python pipeline.py --config configs/cloud.yaml --until quant

# 生成报告
python report.py --root .. --out results/report.md
```

---

## 6. 验收标准

| 指标 | 目标 |
|------|------|
| 端到端 | 云端单卡跑通 12→17 主链路 |
| 断点续跑 | 中断后 `--resume` 不重复已完成阶段 |
| 报告 | `report.md` 含曲线、表格、设备、耗时、seed |
| 扩展 | 至少一个 18/19/20/21/22 的指标 |
| 可复现 | 固定配置与 seed，报告指标可重跑 |

---

## 7. 测试计划

- 阶段依赖与跳过逻辑
- `--until` 截断
- 失败阶段不破坏已有产物
- `report.py` 对缺失字段/空 results 的容错
- dry-run 不实际训练

---

## 8. 风险与局限

- 云端 GPU 成本需提前估算；建议先 tiny + 20 步
- 各阶段资产 gitignored，跨机器需同步 checkpoint
- 小模型端到端指标较弱，报告应如实呈现
- 扩展步骤会显著增加时长，需单独计时

---

## 9. DoD

- [ ] `pipeline.py --help` / `--dry-run` 正常
- [ ] 云端 GPU 跑通 tiny 全链路；本地 CPU 可 dry-run
- [ ] `results/report.md` 自动生成
- [ ] 教程覆盖编排、配置、报告、复现
- [ ] `tests/test_step23_pipeline.py` 通过
- [ ] 根 `README.md` / `AGENTS.md` 登记
