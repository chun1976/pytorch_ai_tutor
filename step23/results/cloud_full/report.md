# Step 23 Capstone 报告

- 生成时间：2026-12-16 13:31:56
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
| git commit | 26f7b8f |
| config | `configs/cloud.yaml` sha 2f0f6067c6f7f876 |
| 起止 (UTC) | 2026-12-16T13:14:57Z → 2026-12-16T13:31:54Z |
| 退出码 | 0 |
| GPU 采样 | 1010 次，峰值显存 1245.0 MB，峰值利用率 100.0% |


## 1. 阶段概览

| 阶段 | 状态 | 耗时 s | CPU s | 开始 (UTC) | 设备 |
|---|---|---|---|---|---|
| prepare | ok | 0.0 | 缺失 | 2026-12-16T13:15:16Z | cuda |
| pretrain | ok | 956.9 | 953.5 | 2026-12-16T13:15:16Z | cuda |
| sft | ok | 24.3 | 24.6 | 2026-12-16T13:31:13Z | cuda |
| quant | ok | 9.3 | 16.8 | 2026-12-16T13:31:38Z | cuda |
| eval | ok | 0.9 | 缺失 | 2026-12-16T13:31:47Z | cuda |
| serve | ok | 2.6 | 缺失 | 2026-12-16T13:31:48Z | cuda |
| extension | ok | 0.6 | 缺失 | 2026-12-16T13:31:50Z | cuda |

## 2. 预训练曲线（step12）

| step | train_loss | val_loss |
|---|---|---|
| 1000 | 0.0304 | 4.6638 |
| 2000 | 0.0156 | 4.3452 |

## 3. SFT

- checkpoint step：400
- val_loss：0.8879

## 4. 量化（int8 PTQ）

| 指标 | 值 |
|---|---|
| PPL fp32 | 91.5175 |
| PPL int8 | 91.8014 |
| PPL 差 | 0.2839 |
| 压缩比 | 3.94x |

## 5. 评估

- 口径：plain LM PPL on step12 val (not completion-only)
- LM PPL：91.6636
- seq_len / batches：512 / 20

## 6. 服务探针（进程内 FastAPI TestClient）

- 请求数 / tokens：10 / 320
- 延迟 p50 / p95：140.1 / 253.1 ms

## 7. 扩展：长上下文 RoPE 对比（Step 19）

| seq_len | factor | raw | pi | ntk |
|---|---|---|---|---|
| 512 | 1.0 | 101.142 | 101.142 | 101.142 |
| 2048 | 4.0 | 181.229 | 202.857 | 95.418 |
| 4096 | 8.0 | 364.396 | 246.228 | 132.336 |

口径：普通 LM PPL（非 completion-only），同一权重只换 RoPE 表。

## 8. 实测 vs 预期

| 指标 | 预期 | 实测 | 偏差 | 判定 | 依据 |
|---|---|---|---|---|---|
| 预训练吞吐 tok/s | 42,500 – 200,000 | 69349.70 | 1.6x 下限 | 符合 | 设备档位 t4，硬门 42,500 = 5× CPU 基线 |
| 总耗时 s | 358 – 1,758 | 1017.00 | 2.8x 下限 | 符合 | 65,536,000 tokens × 6 × 3.4e+06 FLOP |
| int8 压缩比 | ≥ 3.0x | 3.94 | - | 符合 | step15 实测约 3.9x |
| 服务 p95 ms | ≤ 500 | 253.10 | - | 符合 | 进程内 TestClient 探针 |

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
