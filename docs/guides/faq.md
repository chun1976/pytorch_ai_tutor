# 常见问题 FAQ

本页只收集仓库中真实出现过的问题；每条给出原因与处理办法。新问题请先定位到对应 Step 的 README/教程。

## 环境与依赖

**Q：应该用哪个 Python？**
A：项目使用 `.env/` 虚拟环境（Python 3.12）。命令前加 `.env/bin/python`，或 `source .env/bin/activate`。

**Q：依赖安装命令是什么？**
A：见根目录 README 的“安装”：
`pip install torch torchvision tensorboard numpy matplotlib pyyaml jsonschema fastapi uvicorn httpx pytest`；
仅 `action/` 需要 `ultralytics opencv-python Pillow`；Step 05 的 `flash-attn` 是可选项（未装自动回退标准 attention）。

**Q：`import tensorboard` / `torch.utils.tensorboard` 报错？**
A：安装 `tensorboard`；测试中已用 mock 隔离。Step 02 的日志在 `step02/logs/<时间戳>/`，查看命令是 `tensorboard --logdir=logs`（不是 `runs/`）。

## CPU / GPU / Kaggle

**Q：本地没有 GPU 能跑吗？**
A：可以跑 CPU smoke 与测试：设 `CUDA_VISIBLE_DEVICES=""`。训练/调优按约定在云端 GPU（最低 8GB，推荐 Kaggle T4）执行，见 `docs/guides/cloud-gpu-guide.md`。

**Q：T4 上 `--bf16` 有问题吗？**
A：T4 不支持 bf16，Step 12/23 会自动关闭并警告；不要把 bf16 结果当作 T4 的实测。

**Q：`torchrun` 的 DDP 在本地/云端失败？**
A：① 必须用 `torchrun` 启动 DDP 脚本；② `MASTER_PORT` 不要硬编码，torchrun 设置的环境变量优先；③ 保存前创建 `checkpoints/`；④ MNIST 只让 rank 0 下载后 `barrier()`（Step 07 已修复）。T4×2 实测见 `step23/results/ddp_t4x2/`。

**Q：Kaggle 上找不到数据集/结果怎么回传？**
A：内核用递归 `glob /kaggle/input/**/stepXX` 找最新挂载；结果写到 repo 副本再由 `step23/kaggle/push.sh` 拉回。新数据集/内核尽量使用新 slug，避免旧 kernel 固定在旧数据版本。

## 数据与下载

**Q：MNIST / CIFAR-10 下载失败？**
A：缓存分别在 `stepXX/data/MNIST/`、`step04/data/cifar-10-batches-py/`；删掉半成品目录重试。

**Q：Step 12 的 `data/` 能直接提交吗？**
A：不能，`data/` 是生成物且已被 `.gitignore`；用 `prepare_corpus.py` + `tokenizer.py` 重建；仓库只保留 `step12/data_sample/`。

**Q：`prepare_corpus.py` 为什么会出现重复语料？**
A：旧版 `--chars` 会把小语料重复到目标字符数，只适合 smoke。需要**不重复**语料时用 `step18/build_corpus.py`（支持 `--dev-chars/--test-chars` 三方切分，默认 0 保持旧行为）。

**Q：HuggingFace `datasets` 4.x 加载 `wikitext` 报 URI 错误？**
A：新版要求命名空间，使用 `Salesforce/wikitext`；`step18/build_corpus.py` 已优先尝试该仓库并保留旧回退。

## 训练 / 评估 / 复现

**Q：为什么 smoke 会修改 `step*/results/` 的已跟踪文件？**
A：部分 smoke/实验会重写结果 JSON/CSV。提交前用 `git status` 检查并恢复非预期的结果文件（`git checkout -- step*/results`）；若是有意更新结果，需同步文档中的数字。

**Q：`make smoke` 怎么只跑一章、怎么看失败原因？**
A：`ONLY=step25 make smoke`、`TIMEOUT=1800 make smoke`；日志在 `smoke_logs/`，失败时脚本会打印对应日志末尾。

**Q：测试全量有多少项？**
A：当前为 **662 passed, 0 skipped**（#22 归档数据包重算 + 可选 ONNX 导出测试均已通过；未安装 `onnx`/`onnxruntime` 时 ONNX 单项 skip）（`.env/bin/python -m pytest -q`）；各 step 的 README 还列出单步测试命令。

**Q：Step 15/23 checkpoint 不能互相加载？**
A：模型架构/键名不同（如 `model` vs `model_state_dict`），不要跨 step 传入；使用各 step 自己的 checkpoint 目录，或在适配层显式转换。

**Q：Step 27 的“在线学习”会更新模型权重吗？**
A：不会。本课程的 #23 在线学习是非参数化对象/技能版本演化：反馈 → 有界候选合成 → 留出 CI + 回归守护门禁 → promote/reject → 可审计回滚（`step27/online_update.py`）；权重在线更新与灰度/漂移监控属于边界外。详见 `docs/research/online-learning.md`。

**Q：#21b Replay 的结果为什么是 partial，而不是 confirmed？**
A：预注册要求“通用回归差距缩小 ≥50%（benefit）”**且**“领域 H1 效应保留 ≥80%（retention）”同时满足。20% CE Replay 把通用 gap 缩小了 62.8%（benefit 通过），但领域 H1 只保留 36.4%（retention 未达标），所以按预注册判为 `partial`，不写成 confirmed。详见 `docs/research/domain-distillation-replay.md`。

**Q：#21c Replay 10% 的结果是什么？**
A：`not_confirmed`。10% replay 把领域 H1 保留提高到 74.3%（要求 ≥80%），但通用回归 gap 只缩小 42.2%（要求 ≥50%），两项预注册阈值均未达到。结合 #21b（20%：62.8% / 36.4%），10% 与 20% 两档都没有同时满足 benefit + retention。详见 `docs/research/domain-distillation-replay-10.md`。

**Q：#21 Replay 系列最终结论是什么？**
A：三档 Replay（uniform 20% / uniform 10% / late 10%）均未同时满足预注册的 benefit≥50% 与 retention≥80%，该线已收口停止（不再跑 GPU）。总结见 `docs/research/domain-replay-tradeoff.md`；三个完整可验证数据包均保留。

**Q：#21d Late-Replay 结果如何？**
A：`partial`。前 500 步纯 domain KD、后 500 步 20% replay（总 10%）：benefit 通过（通用 gap 缩小 58.8%，ΔCE −0.2362 CI [−0.2450,−0.2273]），retention 保留 72.9% 未达 80%（ΔCE −0.0496 CI [−0.0510,−0.0483]）。uniform 20%、uniform 10%、late 10% 三档都未同时满足 benefit+retention；详见 `docs/research/domain-distillation-replay-late.md`。

**Q：什么是“完整可验证数据包”？旧 E2/#21 有吗？**
A：#21b 起归档汇总 JSON + 原始 `domain_replay_blocks.npz`（30 个块级 CE 数组）+ provenance/manifest（数据/代码/checkpoint SHA）+ 独立校验脚本 `step29/verify_replay.py`（从 npz 重算 gate/CI/PPL/verdict）；checkpoints 在 Kaggle 输出并由 manifest 记录 SHA。旧 E2 v2/#21 只有聚合指标与数据 SHA，没有 per-block 数组与 checkpoint，无法从 JSON 重算 CI；清单见 `docs/research/distillation-verifiable-data.md`。

**Q：#21 领域蒸馏与 E1 领域续训、E2 蒸馏有什么区别？**
A：E1 是继续预训练不蒸馏；E2 是通用 WikiText 上的蒸馏；#21 领域蒸馏在 IMDb 领域语料上验证两件事：H1 领域内 KD 优于同领域 CE 基线，H2 领域模型优于同预算通用 CE 基线。结果见 `docs/research/domain-distillation.md`（通用集回归 +0.4013 已如实记为 trade-off）。

**Q：E2 蒸馏为什么历史上是负结果、后来变成 confirmed？**
A：原始 E2 有 KL `batchmean` 放大 T 倍与双重 label shift 两个 bug；v1 复测改用重复小语料导致教师 PPL 高于学生基线，操纵检查失败；v2 使用 WikiText-103 不重复三方切分、有效教师门槛与 3 seeds，结果 confirmed。详见 `docs/research/E2-retest-2.md`，历史负结果保留。

## 文档与术语

**Q：结果里 `inconclusive` / `manipulation_failed` 是什么意思？**
A：判定规则见 `docs/research/research-protocol.md` 与 `GLOSSARY.md`：CI 跨 0 记 inconclusive；前置操纵检查不通过记 `manipulation_failed`，不写成主假设 confirmed/refuted。
