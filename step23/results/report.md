# Step 23 Capstone 报告

- 生成时间：2026-12-06 09:59:11
- 平台：Linux-6.8.0-138-generic-x86_64-with-glibc2.39
- 设备：cpu
- 已完成阶段：eval, extension, prepare, pretrain, quant, serve, sft
- 失败阶段：无

## 1. 阶段概览

| 阶段 | 状态 | 耗时 s | 设备 |
|---|---|---|---|
| prepare | ok | 0.0 | cpu |
| pretrain | ok | 24.7 | cpu |
| sft | ok | 4.8 | cpu |
| quant | ok | 1.6 | cpu |
| eval | ok | 1.2 | cpu |
| serve | ok | 0.4 | cpu |
| extension | ok | 1.3 | cpu |

## 2. 预训练曲线（step12）

| step | train_loss | val_loss |
|---|---|---|
| 40 | 6.4153 | 6.3981 |
| 80 | 5.7229 | 5.2958 |

## 3. SFT

- checkpoint step：60
- val_loss：4.7992

## 4. 量化（int8 PTQ）

| 指标 | 值 |
|---|---|
| PPL fp32 | 187.8949 |
| PPL int8 | 187.8724 |
| PPL 差 | -0.0224 |
| 压缩比 | 3.94x |

## 5. 评估

- 口径：plain LM PPL on step12 val (not completion-only)
- LM PPL：187.2129
- seq_len / batches：128 / 4

## 6. 服务探针（进程内 FastAPI TestClient）

- 请求数 / tokens：3 / 24
- 延迟 p50 / p95：22.0 / 32.3 ms

## 7. 扩展：长上下文 RoPE 对比（Step 19）

| seq_len | factor | raw | pi | ntk |
|---|---|---|---|---|
| 128 | 1.0 | 4.422 | 4.422 | 4.422 |
| 256 | 2.0 | 4.442 | 4.434 | 4.441 |
| 512 | 4.0 | 5.327 | 5.313 | 5.319 |

口径：普通 LM PPL（非 completion-only），同一权重只换 RoPE 表。

## 8. 复现

```bash
cd step23
python pipeline.py --config configs/tiny.yaml --dry-run
python pipeline.py --config configs/tiny.yaml
python report.py --results results
```

## 9. 说明

- 训练与指标均在 `step23/results/` 留痕；每个阶段可单独重跑（`--only`）。
- `--resume` 语义：状态文件记录已完成阶段，资产存在时跳过；`--force` 强制重跑。
- tiny 档位是 CPU smoke，指标不代表模型质量；cloud 档位用同一份代码。
