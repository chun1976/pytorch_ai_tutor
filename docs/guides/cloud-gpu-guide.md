# 云端 GPU 运行指南（Step 12–23）

> 适用范围：**模型训练与调优**（预训练、SFT、DPO/PPO、QLoRA、MoE、长上下文、多模态、蒸馏）
> 不适用范围：数据准备、文档、纯 CPU 可完成的 smoke/推理（本地即可）
> **最低显存要求：8 GB**（T4 16GB 起步；8GB 卡需降低 batch/seq）。

---

## 1. 本地 / 云端分工

| 任务 | 运行位置 | 说明 |
|------|----------|------|
| 数据准备、tokenizer、去重 | 本地 CPU | 不依赖 GPU |
| 单元测试、`--max-steps 20` smoke | 本地 CPU | 只验证代码正确性 |
| 预训练、SFT、DPO/PPO | **云端 GPU** | 本课程默认执行环境 |
| QLoRA / 量化校准 / MoE 训练 | **云端 GPU** | 需要 CUDA |
| 评估、报告生成 | 本地 CPU 或云端 | 取决于模型大小 |
| 推理服务 / 压测 | 本地 CPU 或云端 | Step 17 可选 GPU |

> 本机 T600 的 cuDNN 当前不可用，训练一律走云端，避免环境问题干扰课程。

---

## 2. 推荐实例

| 课程范围 | 最低显存 | 推荐实例 |
|----------|----------|----------|
| Step 12 tiny / Step 11 SFT | 8 GB | T4 16GB（8GB 卡：batch 1–2 + grad-accum） |
| Step 12 small / DPO / PPO | 16 GB | T4 16GB / L4 24GB |
| Step 12 base / QLoRA 0.5B | 24 GB | L4 24GB / A10 24GB |
| MoE / 多模态 / 长上下文 | 24–40 GB | A100 40GB（或按需） |

CPU 只用于 smoke：`--device cpu --max-steps 20`。

---

## 3. 环境准备

```bash
# Python 3.12
python -m venv .venv && source .venv/bin/activate

# CUDA 12.x 版 PyTorch（按云厂商驱动选择 cu121/cu124）
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 项目依赖
pip install -r requirements-dev.txt
pip install -r step12/requirements.txt   # 按当前 step 安装

# 验证
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 4. 运行约定

1. **设备**：训练脚本默认 `--device auto`；云端显式写 `--device cuda`，便于日志审计。
2. **精度**：
   - Ampere 及以上（A10/A100/L4）：`--bf16`
   - T4/V100：使用 fp16（脚本自动或 `--fp16`）
   - 不支持的卡：退回 fp32，并降低 batch
3. **Batch / 显存**：
   - OOM 时优先降 `--batch-size`，再用 `--grad-accum` 保持有效 batch
   - 长序列步骤先降 `--seq-len`，不要先减模型层数
4. **步数**：课程 smoke 用 `--max-steps 20/50`；正式实验用文档中的 200/500 步。
5. **检查点**：`checkpoints/` 与 `data/` 默认 gitignored；训练结束把 `results/*.json` 提交，checkpoint 用对象存储/rsync 同步。
6. **成本控制**：
   - 先用 tiny + 20 步验证脚本
   - 正式跑之前固定 seed、记录 commit
   - 设置 `--sample-every` 较大，减少生成开销

---

## 5. 各 Step 的云端命令示例

```bash
# Step 12 预训练（tiny）
cd step12
python prepare_corpus.py --chars 2000000
python tokenizer.py --corpus data/train.txt --vocab-size 4096 --out data/tokenizer.json
python train_pretrain.py --preset tiny --device cuda --bf16 --max-steps 2000

# Step 12 指令微调（同一 base）
python sft_from_base.py --pretrained checkpoints/latest.pt --device cuda --bf16 --max-steps 500

# Step 13 DPO
cd ../step13
python make_preference_data.py
python train_rm.py --epochs 3 --device cuda
python dpo_train.py --sft-checkpoint ../step11/checkpoints/latest.pt --device cuda --max-steps 500

# Step 15 QLoRA
cd ../step15
python qlora_nf4.py --steps 200 --device cuda
```

> 具体 batch/seq 参数见各 step 文档；以上只演示设备与精度开关。

---

## 6. 结果与复现

每次云端实验至少记录：

- git commit
- `nvidia-smi` 型号与显存
- 命令与 `--seed`
- `results/*.json`（loss、PPL、tokens/s）
- 是否使用 bf16/fp16

文档中的「实测数字」若来自 CPU，会标注 `CPU baseline`；云端 GPU 结果应另起一列或单独记录，避免混用。

---

## 7. 常见问题

| 问题 | 处理 |
|------|------|
| `CUDA available=False` | 检查驱动/CUDA 版本；重装对应 cuXXX 的 torch |
| `CUDNN_STATUS_NOT_INITIALIZED` | 云端镜像 cuDNN 不匹配；换镜像或重装 |
| OOM | 降 batch → 降 seq → 开 grad-accum → 换更大卡 |
| bf16 报错 | 显卡不支持；改用 fp16 或 fp32 |
| 结果不可复现 | 固定 seed；确认 `torch.backends.cudnn.deterministic` 需求 |
| checkpoint 太大 | 只同步 `best.pt`；`latest.pt` 可重建 |

---

## 8. 与课程文档的关系

- 规划：[docs/plans/大模型课程规划.md](../plans/大模型课程规划.md)
- 实施计划：[docs/plans/完善实施计划.md](../plans/完善实施计划.md)
- 各 Step 文档中的 CPU 数字仅作为**正确性基线**；正式训练以云端 GPU 为准。

---

## Kaggle 实测备注（2026-12）

- **单卡 T4**：Step 23 `cloud_smoke` 105 s；`cloud` 全量（2000 步/seq512）1017 s（预训练 956.9 s，69,349 tok/s）；
- **双卡 T4×2**：Step 07 DDP 已验证（NCCL，2 epoch，Test Acc 95.1%）；踩过的坑：
  证据在 `step23/results/ddp_t4x2/`（`ddp.log`、`suite_state.json`）。踩过的坑：`MASTER_PORT` 不能硬编码、保存前要建 `checkpoints/`、MNIST 要 rank0 先下再 barrier；
- **T4 无 bf16**：pipeline 自动关闭并警告；
- **#21 领域蒸馏**：IMDb + WikiText 共享 tokenizer，教师门槛通过，H1/H2 confirmed；单内核 T4 822.1 s；通用 test 回归 +0.4013 留档；
- **#21b Replay**：80/20 混合领域蒸馏，数据 8 SHA 与 #21 全匹配；单内核 T4 833.5 s；benefit 通过（gap 缩小 62.8%），retention 未达 ≥80%（36.4%）→ **partial**；完整可验证数据包（blocks.npz + 13 checkpoint SHA + verify 脚本）；
- **#21c Replay 10%**：90/10 混合领域蒸馏；单内核 T4 848.8 s；benefit gap 缩小 42.2%（<50%）、retention 74.3%（<80%）→ **not_confirmed**；完整可验证数据包同标准；
- **#21d Late-Replay**：前 500 步 domain、后 500 步 20% replay；单内核 T4 871.4 s；benefit gap 缩小 58.8%（过）、retention 72.9%（<80%）→ **partial**；完整可验证数据包同标准；
- **E2 蒸馏复测 v2**：WikiText-103 三方切分 + 有效教师门槛 + 3 seeds，单内核 T4 721.9 s；
  gate ΔCE −0.3345 CI [−0.3387,−0.3301]；test PPL 6.782 vs 7.192，ΔCE −0.0588 CI [−0.0601,−0.0573] → confirmed；
- **队列**：排队不消耗 GPU 配额；结果用 `step23/kaggle` + `collect_results.py` 回传。
