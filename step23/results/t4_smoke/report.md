# Step 23 Capstone 报告

- 生成时间：2026-12-07 04:42:45
- 平台：kaggle
- 设备：Tesla T4
- 已完成阶段：eval, extension, prepare, pretrain, quant, serve, sft
- 失败阶段：无

## 0. 运行证据（设备 / 版本 / 提交）

| 项 | 值 |
|---|---|
| 平台 | kaggle |
| 设备 | Tesla T4 |
| 显存 | 14.6 GB |
| 算力等级 | 7.5 |
| 驱动 | 580.178.04 |
| torch / cuda | 2.11.0+cu130 / 13.0 |
| git commit |  |
| config | `configs/cloud_smoke.yaml` sha 160dd813f5b1d141 |
| 起止 (UTC) | 2026-12-07T04:40:58Z → 2026-12-07T04:42:43Z |
| 退出码 | 0 |
| GPU 采样 | 102 次，峰值显存 755.0 MB，峰值利用率 92.0% |


## 1. 阶段概览

| 阶段 | 状态 | 耗时 s | CPU s | 开始 (UTC) | 设备 |
|---|---|---|---|---|---|
| prepare | ok | 0.0 | 缺失 | 2026-12-07T04:41:16Z | cuda |
| pretrain | ok | 69.5 | 61.4 | 2026-12-07T04:41:16Z | cuda |
| sft | ok | 8.5 | 7.5 | 2026-12-07T04:42:26Z | cuda |
| quant | ok | 3.7 | 5.8 | 2026-12-07T04:42:34Z | cuda |
| eval | ok | 0.6 | 缺失 | 2026-12-07T04:42:38Z | cuda |
| serve | ok | 1.3 | 缺失 | 2026-12-07T04:42:39Z | cuda |
| extension | ok | 0.4 | 缺失 | 2026-12-07T04:42:40Z | cuda |

## 2. 预训练曲线（step12）

| step | train_loss | val_loss |
|---|---|---|
| 200 | 2.3438 | 3.3388 |
| 400 | 0.7525 | 3.6353 |

## 3. SFT

- checkpoint step：100
- val_loss：2.2109

## 4. 量化（int8 PTQ）

| 指标 | 值 |
|---|---|
| PPL fp32 | 54.8917 |
| PPL int8 | 54.8093 |
| PPL 差 | -0.0823 |
| 压缩比 | 3.94x |

## 5. 评估

- 口径：plain LM PPL on step12 val (not completion-only)
- LM PPL：56.0379
- seq_len / batches：256 / 10

## 6. 服务探针（进程内 FastAPI TestClient）

- 请求数 / tokens：5 / 80
- 延迟 p50 / p95：74.2 / 181.3 ms

## 7. 扩展：长上下文 RoPE 对比（Step 19）

| seq_len | factor | raw | pi | ntk |
|---|---|---|---|---|
| 256 | 1.0 | 27.833 | 27.833 | 27.833 |
| 512 | 2.0 | 61.738 | 68.017 | 56.922 |
| 1024 | 4.0 | 73.986 | 97.544 | 57.384 |

口径：普通 LM PPL（非 completion-only），同一权重只换 RoPE 表。

## 8. 实测 vs 预期

| 指标 | 预期 | 实测 | 偏差 | 判定 | 依据 |
|---|---|---|---|---|---|
| 预训练吞吐 tok/s | 42,500 – 200,000 | 53729.30 | 1.3x 下限 | 符合 | 设备档位 t4，硬门 42,500 = 5× CPU 基线 |
| 总耗时 s | 46 – 202 | 105.00 | 2.3x 下限 | 符合 | 3,276,800 tokens × 6 × 3.4e+06 FLOP |
| int8 压缩比 | ≥ 3.0x | 3.94 | - | 符合 | step15 实测约 3.9x |
| 服务 p95 ms | ≤ 500 | 181.30 | - | 符合 | 进程内 TestClient 探针 |

同档位历史（不含本次）：
- 无同档位历史（首次在该设备档位运行，或历史被清空）

全部指标落在预期窗口内。


## 9. 复现

```bash
cd step23
python pipeline.py --config configs/tiny.yaml --dry-run
python pipeline.py --config configs/tiny.yaml
python capstone_report.py --results results
```

## 10. 说明

- 训练与指标均在 `step23/results/` 留痕；每个阶段可单独重跑（`--only`）。
- `--resume` 语义：状态文件记录已完成阶段，资产存在时跳过；`--force` 强制重跑。
- tiny 档位是 CPU smoke，指标不代表模型质量；cloud 档位用同一份代码。
