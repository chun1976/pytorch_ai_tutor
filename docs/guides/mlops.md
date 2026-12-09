# MLOps（选修，不设章节）

**结论**：Kubeflow / MLflow 属于平台工程，不是算法课程内容。本页把"课程已有对应机制"
列清楚，说明路线图第 28 项为什么不做章节，而不是留空。

## 为什么不设章节

- 需要集群与运维权限，课程环境（单卡/双卡 T4）无法稳定复现；
- 与已有机制重叠：实验记录、模型注册、门禁都已经用更轻的方式实现。

## 已有机制对照

| MLOps 概念 | 课程里的等价物 |
|---|---|
| 实验记录 | `step23/results/*.json` + `run_manifest.json`（设备/版本/config hash） |
| 模型注册 | `step22/continuous_dev.py` 的版本注册表 + `step27` 技能库版本 |
| 发布门禁 | 研究协议（CI 下界 > 0）+ `continuous_dev` 的版本门禁 |
| 产物交付 | `step23/collect_results.py`（handoff zip） |
| 评测回归 | `step16/eval_harness.py`、`make smoke` |

## 选修练习（无验收）

1. 用 MLflow tracking 把 `step23` 的三次运行记录成三次 experiment，比较指标；
2. 写一个"模型注册"脚本：只有通过 `eval_harness` 阈值才允许登记新版本；
3. 不要求接入 Kubeflow。

## 边界

平台选型与运维不在课程评分内；这里只保证"概念—已有实现"的映射不悬空。
