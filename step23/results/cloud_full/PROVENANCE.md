# 这份结果的来源（cloud 全量档）

| 项 | 值 |
|---|---|
| 平台 | Kaggle（`torch-ai-tutor-cloud-full` v1） |
| 设备 | Tesla T4，capability 7.5，14.6 GB |
| 镜像 | torch 2.11.0+cu130 / cuda 13.0 |
| 配置 | `configs/cloud.yaml`，sha256 `2f0f6067c6f7f876`（2000 步 × 16 × accum 4 × seq 512） |
| 代码指纹 | `pipeline.py 26a339e3ec`、`expectations.py b9f780b19a`（与提交时 HEAD 一致） |
| 起止 (UTC) | 2026-12-16T13:14:57Z → 13:31:54Z（**1017 s**） |
| 退出码 | 0 |
| GPU 采样 | 1010 次，峰值显存 **1245 MB**，峰值利用率 **100%** |

T4 不支持 bf16，pipeline 自动关闭并打印警告（manifest `bf16_supported: false`）。
