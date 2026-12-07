# 这份结果的来源

| 项 | 值 |
|---|---|
| 平台 | Kaggle（无交互推送，`step23/kaggle/push.sh`） |
| 设备 | Tesla T4，capability 7.5，14.6 GB |
| 镜像 | torch 2.11.0+cu130 / cuda 13.0 / driver 580.178.04 |
| 代码版本 | 提交 `d19174e`（dataset 标题 `torch-ai-tutor code (d19174e)`） |
| 数据集 | `waynechun/pytorch-ai-tutor-code`（1.29 MB，388 文件） |
| Kernel | `waynechun/torch-ai-tutor-capstone` v2 |
| 配置 | `configs/cloud_smoke.yaml`，sha256 `160dd813f5b1d141` |
| 起止 (UTC) | 2026-12-07T04:40:58Z → 04:42:43Z（105 s） |
| 退出码 | 0 |

`run_manifest.json` 里的 `git_commit` 是空字符串：容器内没有 `.git`（代码以归档形式挂载）。
上面记录的版本号来自数据集构建时的 `git archive HEAD`。后续版本已在 staging 里写入
`VERSION` 并由 kernel 注入 `GIT_COMMIT`，下一次运行会自动填上。

`bf16_supported: false` 是预期行为——T4 是 Turing 架构，pipeline 检测到
compute capability 7.5 后自动关闭 bf16，日志里有对应的 `[warn]`。
