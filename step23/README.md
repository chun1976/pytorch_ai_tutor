# Step 23：Capstone（端到端 mini-LLM）

> **状态**：✅ v1 已实现（pipeline 阶段编排 + report 自动生成；tiny 档 CPU 跑通，cloud 档同代码）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 23
> **依赖**：Step 12（预训练/SFT）、Step 15（量化工具）、Step 17（服务）、Step 19（长上下文扩展）
> **教程**：[step-23-capstone.md](step-23-capstone.md)

---

## 1. 这一步检验什么

前面每一步都是单点实验。Capstone 只问四件事：

1. 资产能否串起来（tokenizer / checkpoint / 数据）；
2. 指标是否同口径；
3. 失败能否定位（哪一步坏了、产物还在不在）；
4. 别人能否按报告复现。

---

## 2. 目录

```
step23/
├── pipeline.py       # 阶段编排：prepare → pretrain → sft → quant → eval → serve → extension
├── quant_gpt.py      # Step 12 GPT 的 int8 PTQ（复用 step15.quant_utils）
├── capstone_report.py # results/*.json → report.md（缺字段不崩）
├── configs/tiny.yaml # CPU smoke（80 + 60 步）
├── configs/cloud.yaml# 单卡 GPU（2000 + 400 步，seq 512）
├── requirements.txt
└── results/          # 阶段 JSON、state.json、report.md
```

---

## 3. 阶段与产物

| 阶段 | 做什么 | 产物 |
|------|--------|------|
| prepare | 校验 tokenizer/语料/SFT 数据，记录指纹 | `prepare.json` |
| pretrain | 调用 step12 预训练（tiny） | `checkpoints/pretrain/latest.pt`、`results/pretrain/pretrain.json` |
| sft | 从 pretrain 做指令微调 | `checkpoints/sft/sft.pt`、`sft.json` |
| quant | int8 PTQ（**自行实现 GPT 适配层**，见 §5） | `ptq.json` |
| eval | 同一 checkpoint 的 LM PPL | `eval.json` |
| serve | 进程内 FastAPI TestClient 探针 | `serve.json` |
| extension | Step 19 RoPE 扩展的 PPL 对比 | `extension.json` |
| report | 汇总 → 报告 | `report.md` |

断点语义：`state.json` 记录已完成阶段；只有"状态已完成 **且** 产物存在"才跳过，`--force` 强制重跑。

---

## 4. 实测（tiny，CPU，单线程）

| 指标 | 值 |
|------|----|
| 预训练 | 80 步，val_loss **5.2958**，24.7s |
| SFT | 60 步，val_loss **4.7992**，4.8s |
| 量化 | PPL 187.8949 → **187.8724**（Δ −0.0224），压缩 **3.94x**，1.6s |
| 评估 | LM PPL **187.2129**（4 batch × 8，seq 128），1.2s |
| 服务探针 | 3 请求，p50 **22.0ms**，p95 **32.3ms** |
| 扩展（RoPE） | 128：4.422（三种相同）；256：raw 4.4416 / pi 4.4338 / ntk 4.4411；512：raw 5.3267 / pi 5.3127 / ntk 5.3186 |
| 总耗时 | ~35s（不含报告） |

**口径说明**：评估是普通 LM PPL（非 completion-only），与量化阶段相同但采样批次不同，
187.21 与 187.89 的差异来自 batch 组成，不是错误。

---

## 4b. 实测（`cloud_smoke`，Kaggle T4，2026-12-07）

证据存档：`step23/results/t4_smoke/`（report、manifest、GPU 采样、各阶段日志与 json）。
来源与版本见同目录 `PROVENANCE.md`。

| 指标 | T4 实测 | CPU 对照（同配置） |
|---|---|---|
| 预训练吞吐 | **53,726 tok/s**（400 步中位） | 9,513 tok/s |
| 总耗时 | **105 s** | 476 s |
| 预训练 loss | 7.14 → 0.75（val 3.34@200 → 3.64@400） | 7.27 → 0.73 |
| SFT val_loss | 2.2109 | 2.17 |
| int8 PTQ | PPL 54.89 → 54.81（Δ −0.08），**3.94x** | 47.33 → 47.29（Δ −0.04） |
| 评估 LM PPL | 56.04 | 48.82 |
| 服务探针 | p50 74.2 ms / p95 181.3 ms | p50 57.6 / p95 62.5 |
| GPU | 峰值显存 755 MB，峰值利用率 92%，均值 17.8% | — |
| 长上下文 | 512: ntk 56.9 < raw 61.7 < pi 68.0；1024: ntk 57.4 < raw 74.0 < pi 97.5 | 同方向 |

**三个结论（都有数据支撑）**

1. **硬门是紧的**：T4 吞吐 53,726 只比硬门 42,500 高 1.26 倍。5× CPU 基线对 T4 这种卡
   余量很小，若换更慢的卡或驱动，可能被误判"偏低"。调参入口在 `expectations.py` 的
   `HARD_GATE_FACTOR`，需要时按档位区分。
2. **bf16 自动降级生效**：T4 是 7.5，日志有 `[warn] ... disabling bf16`，运行没有因此失败。
3. **同 seed 不同设备结果不同**：PPL 56.0（T4）vs 48.8（CPU）。差异来自初始化/算子实现，
   说明"可复现"的边界是**流程与配置**，不是逐位相同的数值。报告里不应把两者当同一实验的重复。

## 4d. 实测（`cloud` 全量档，Kaggle T4，2026-12-16）

证据存档：`step23/results/cloud_full/`（报告、manifest、各阶段 JSON、预训练曲线与回溯日志、GPU 采样）。
来源见同目录 `PROVENANCE.md`。

| 阶段 | 耗时 | 结果 |
|---|---|---|
| 预训练（2000 步，seq 512，65.5M token） | **956.9 s** | 中位 **69,349 tok/s**；val_loss 4.664@1000 → **4.345@2000** |
| SFT（400 步） | 24.3 s | val_loss **0.888** |
| int8 PTQ（100 样本，seq 512） | 9.3 s | PPL 91.52 → 91.80（Δ **+0.2839**），压缩 **3.94x** |
| 评估（20 batch × 8，seq 512） | 0.9 s | LM PPL **91.66** |
| 服务探针（10 请求） | 2.6 s | p50 140.1 ms / p95 **253.1 ms** |
| 扩展（RoPE，512/2048/4096） | 0.6 s | 见下表 |
| **总计** | **1017 s（约 17 分钟）** | 四条预期判定全部 ✅ |

长上下文（模型在 512 训练）：

| seq_len | raw | pi | ntk |
|---|---|---|---|
| 512 | 101.14 | 101.14 | 101.14 |
| 2048 | 181.23 | 202.86 | **95.42** |
| 4096 | 364.40 | 246.23 | **132.34** |

**三条读法**：

1. **耗时符合预期窗口**：实测 1017 s，落在 `expectations.py` 算出的 358–1758 s 内；
   实际上比最初"30–60 分钟"的粗估快得多，主要因为吞吐达到 69k tok/s（高于下界 1.6 倍）。
2. **NTK 在长上下文外推上明显占优**：4096 时 NTK 132 优于 PI 246 与 raw 364；
   与 Step 19 的方向一致，但这里是完整全量档、不同训练步数下的再次复现。
3. **int8 PTQ 的 PPL 代价随训练更充分而略增**：Δ +0.28（cloud_smoke 为 −0.08），
   压缩比持平 3.94x；说明"Δ 接近 0"不是普遍定律，报告里应给出具体数值而非只说"无损"。

## 4c. GPU 回填（Kaggle T4，2026-12-08）

为验证"这些步骤在 GPU 上也成立"，用 `experiments/backfill/suite.py` 在一个会话里顺序跑 13 个实验。
原始产物在 `step23/results/kaggle_backfill*/`（体积大，不入库）。

| 实验 | 结果 | 状态 |
|---|---|---|
| small 预训练（1200 步，seq 512） | **26,018 tok/s**，795 s；loss 7.31 → 0.03 | ✅ 吞吐可信，质量过拟合 |
| SFT（300 步） | val_loss **4.304 → 0.578** | ✅ |
| 奖励模型（从头，2 epoch） | 准确率 **0.771** | ✅ |
| DPO / PPO / GRPO | 98 / 40 / 40 步跑通 | ✅ 机制可用 |
| int8 PTQ（small） | PPL **58.82 → 58.89**（Δ +0.07），**3.96x** | ✅ |
| RoPE 4096 外推 | 四种方法检索率**全 0**（512 也全 0） | ⚠️ 地板效应，不可比 |
| 2 卡 DDP | 修复端口硬编码/目录/并发下载后在 T4×2 跑通：2 epoch，Test Acc **95.1%** | ✅ |
| CLIP（300 步，从头） | digit acc **0.879**，caption R@1 **0.299** | ✅ |
| caption（冻结视觉，200 步） | exact-match **0.83**，token acc **0.993** | ✅ |

**读法**：除 RoPE 地板效应外均为可运行证据；DDP 早先的 TCPStore 超时是旧代码硬编码 `localhost:12357`，修复后已在 T4×2 验证。

## 5. 集成时发现的真问题

Step 15 的 `quantize_ptq.py` 面向 Step 13/14 的 `DecoderOnlyLM`：

- 加载键是 `model_state_dict`，Step 12 是 `model`；
- 配置键是 `model_config`，Step 12 是 `config`；
- 模块结构也不同。

直接传 `sft.pt` 会 `KeyError: 'model_state_dict'`。Capstone 的 `quant_gpt.py` 用 **step15 的
`QuantLinear` / `model_size_mb`** 对 Step 12 GPT 做同一套 per-channel int8 量化，并把这一差异写进报告。
这正是 capstone 应该暴露的问题：**"每一步都能跑"不等于"每一步能串起来"**。

---

## 6. 运行

```bash
cd step23 && source ../.env/bin/activate
export CUDA_VISIBLE_DEVICES=""

python pipeline.py --dry-run                 # 只打印命令，不写任何产物
python pipeline.py                           # tiny 全链路（~35s）
python pipeline.py --until quant             # 截断
python pipeline.py --only extension --force  # 单阶段重跑
python pipeline.py --config configs/cloud.yaml --device cuda   # 云端
bash notebook_setup.sh                       # 任意单卡/Notebook：检查设备 → 补数据 → dry-run → 跑
python collect_results.py                    # 打包 results/ 并打印可粘贴摘要（handoff zip）
python token_check.py                        # 校验 ModelScope / AI Studio token 是否可读
bash run_and_record.sh                       # GPU 跑一次并全程留档（日志 + manifest + zip）
```

**T4/P100 兼容**：T4（Turing）与 P100（Pascal）都不支持 bf16，pipeline 检测到
compute capability < 8 会自动关闭 `bf16` 并打印警告，而不是让 step12 的 autocast 报错。

### 留档运行（两个平台同一入口）

```bash
bash run_and_record.sh                                     # 默认 cloud_smoke
CONFIG=configs/cloud.yaml bash run_and_record.sh            # 全量
PLATFORM=modelscope RUN_ID=ms_a10 bash run_and_record.sh     # 手工标记平台/批次
```

产物（都在 `step23/results/`）：

| 文件 | 内容 |
|---|---|
| `logs/<platform>_<config>_<run_id>.log` | 完整 stdout+stderr，含 dry-run 与每个 stage |
| `run_manifest.json` | 平台、GPU 型号、显存、算力等级、驱动、torch/cuda、git commit、config hash、**checkpoint 的 sha256 与参数量**、起止时间、退出码 |
| `measured_history.jsonl` | 每次运行的实测值序列（同档位可比），与预期窗口分开存放 |
| `environment.txt` | `pip freeze` 快照，解释"同一份代码、不同依赖、不同数字" |
| `handoff/step23_handoff.zip` | report.md + 全部 stage json + 预测曲线 + **日志 + manifest** |

`run_and_record.sh` 用 `tee` 记录整段输出，因此 **GPU 检查失败也会留下日志与 manifest**（`exit_code` 非 0），
不会出现"跑挂了但没证据"。

### 预期窗口与判定（可复现核心）

预期不是写死在文档里的数字，而是 `expectations.py` 按配置算出来的窗口，**每次运行自动比对**。
tiny 模型只有约 3.1M 参数，GPU 上瓶颈是"进程启动 + 数据加载"，不是算力，所以窗口刻意放宽。

| 档位 | pretrain tokens（含 grad_accum） | A10 24G | A100 40/80G | T4 16G |
|---|---|---|---|---|
| `cloud_smoke`（400×16×256×2） | 3.28M | 0.6–2.5 分钟 | 0.6–2.3 分钟 | 0.8–3.4 分钟 |
| `cloud`（2000×16×512×4） | 65.5M | 2.3–12.9 分钟 | 1.6–7.5 分钟 | 6–29 分钟 |

推导（可复核）：

```
每 token ≈ 6·N = 6 × 3.1e6 ≈ 1.9e7 FLOP
tokens = steps × batch × seq × grad_accum      # step12 的有效 batch
吞吐窗口 = 设备峰值 × MFU 2–10%（小模型 launch-bound） / 1.9e7
总耗时窗口 = tokens / 吞吐 + 固定开销 30–120s（4 个 stage 的 python/torch 启动 + 数据加载）
```

本机 CPU 基线实测（i7-11800H，`tiny.yaml` 80 步）：**中位 8.5k tok/s**，约 1.6e11 FLOP/s。
若 GPU 的 `tokens_per_sec` 还是 8–10k，判定会直接标 **偏低**——这是"悄悄退回 CPU"的唯一可靠信号。

`report.md` 的 **## 8. 实测 vs 预期** 会给出这样的表：

| 指标 | 预期 | 实测 | 判定 |
|---|---|---|---|
| 预训练吞吐 tok/s | 100,000 – 600,000 | 130000 | 符合 |
| 总耗时 s | 36 – 153 | 120.0 | 符合 |
| int8 压缩比 | ≥ 3.0x | 3.90 | 符合 |
| 服务 p95 ms | ≤ 500 | 30 | 符合 |

判定分两层，别混用：

- **硬门**：吞吐必须 ≥ 5× CPU 基线（8,500 × 5 ≈ 42,500 tok/s），否则判 **偏低**——专门抓"假 GPU"
  （build 回了 CPU、bf16 被关、模型根本没上卡）。
- **参考窗口**：宽区间，只用来发现"快得离谱"或"慢得离谱"，不承担精确性。

任一指标超出窗口，报告会点名并提示先查 `[warn]` 行、`*_gpu.csv` 是否有采样、以及该阶段日志尾部。
`collect_results.py` 的摘要里也有一行 `预期核对: ... 符合 | ... 偏低`。

**实测与预期不互相替换**：预期由 `expectations.py` 从配置推算，实测只追加到
`measured_history.jsonl`；报告里会写"同档位历史中位 X（n=2），本次 Y（+1.6%）"。
把某台机器的成绩回填成预期，会让下一台同型号机器被误判——这条决策记在
`docs/adr/0002-expectation-windows-vs-measured-history.md`。

**调参入口**：`expectations.py` 顶部的 `TIER_THROUGHPUT`、`OVERHEAD_S`、
`CPU_BASELINE_TPS`、`HARD_GATE_FACTOR`、`QUANT_MIN_COMPRESSION`。
换机器或换模型规模时改这里，文档不用跟着改。

### Kaggle：全自动（无需手动点开始）

Kaggle 是三者中唯一有"启动/查询/取结果"API 的平台，因此可以完全由命令行驱动：

```bash
export KAGGLE_USERNAME=你的用户名          # 公开信息，不是密钥
export KAGGLE_API_TOKEN=KGAT_...           # 设置 → API → Generate New Token
bash step23/kaggle/push.sh --dry-run        # 先看计划，不消耗配额
bash step23/kaggle/push.sh                  # 上传 → 跑 → 下载
```

`push.sh` 做的四件事：

1. `git archive HEAD` 打包**已提交**的树（385 个文件 / 5.5MB，不含 `.env`、checkpoint、数据缓存）；
2. 创建或更新私有 dataset，把代码送进 `/kaggle/input/`；
3. 推送 kernel（`enable_gpu`、`enable_internet`、`machine_shape: NvidiaTeslaT4`）；
4. 轮询状态直到结束，把输出下载到 `step23/results/kaggle/`。

注意三点：

- **`KGAT_` 开头的 token 不能写进 `kaggle.json`**，只能走 `KAGGLE_API_TOKEN` 或 `~/.kaggle/access_token`；
- Kaggle 默认可能给 **P100（sm_60）**，现代 PyTorch wheel 不支持；`notebook_setup.sh` 现在会在
  `compute capability < 7.0` 时直接报错退出，`push.sh` 也会尽量用 `--accelerator NvidiaTeslaT4` 固定型号；
- 需要账号完成**手机验证**才能开 GPU 与 Internet（一次性）。

### 运行手册（按此顺序，别跳步）

1. **两边都先跑 `cloud_smoke`**（0.6–3 分钟）。配置本身有问题时，不要先烧 10 分钟跑 `cloud`。
2. 看摘要里的 `预期核对` 行：出现 `偏低` 就停，按下面顺序排查，**不要先改代码**：
   1. 日志里搜 `[warn]`（bf16 是否被关）和 `device` 行；
   2. 看 `*_gpu.csv` 有没有采样——没有采样说明根本没在 GPU 上；
   3. 同一 config 再跑一次，排除一次性抖动；
   4. 以上都排除，才怀疑代码。
3. smoke 判定通过后，在**同一台机器**再跑一次 smoke，记录两次吞吐/耗时之差，作为该平台的噪声基线。
4. 最后才跑 `cloud` 全量。

> 两次 smoke 的差异会进 `measured_history.jsonl`，报告里直接给出"同档位中位 vs 本次"。

### Token 能做什么

`MODELSCOPE_API_TOKEN` / `AISTUDIO_ACCESS_TOKEN` 是**产物通道**，不是算力通道：它们只能
下载/上传模型与数据集，**不能启动或连接 GPU Notebook**。真实校验必须落到"自己的仓库"上
（公开仓库匿名也能读，验不出 token 对错）：

```bash
python token_check.py                                     # 只看变量是否存在 + 格式
python token_check.py --modelscope-repo <你的用户名>/<仓库>   # 真实鉴权（该仓库必须是你自己的）
python token_check.py --aistudio-repo <你的用户名>/<仓库>     # 需要 pip install aistudio-sdk
```

**浏览器 Notebook 环境（按适配度排序）**：

| 平台 | GPU | bf16 | 备注 |
|---|---|---|---|
| 魔搭 ModelScope | A10 24G | ✅ | 最接近 Colab，首选；每月免费时长 |
| 百度 AI Studio | V100 / A100 | V100 ❌ / A100 ✅ | 需实名；联网受限，用 `PIP_INDEX_URL` 指向镜像源 |
| Google Colab | T4（Pro: L4/A100） | T4 ❌ | 临时盘，注意保存 |
| Kaggle | P100 / 2×T4 | ❌ | 30 小时/周；**需手动开 Internet**；Save Version 固化 |
| 腾讯 Cloud Studio | T4 | ❌ | VS Code 体验，按分钟计费 |

```bash
# 任意平台：先确认 GPU，再跑 smoke
bash notebook_setup.sh
CONFIG=configs/cloud.yaml bash notebook_setup.sh        # 跑通后换全量
WORKDIR=/home/aistudio/work bash notebook_setup.sh      # 仓库不在当前目录
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash notebook_setup.sh
```

脚本会拒绝昇腾 NPU / ROCm（DCU）环境并说明原因——本章只支持 CUDA/CPU。

`cloud_smoke.yaml` 是 400 步预训练 + 100 步 SFT（seq 256），T4/P100 上 10 分钟内出报告；
跑通后再换 `cloud.yaml`。

---

## 7. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step23_pipeline.py -q
# 6 passed
```

覆盖：`--only`/`--until` 阶段选择、跳过条件（状态 + 产物 + force）、state 往返、
dry-run 不创建任何产物、报告对缺失字段的容错、报告数值渲染。

---

## 8. 验收对照

| 指标 | 目标 | 实测 | 结论 |
|------|------|------|------|
| 端到端 | 单卡跑通 12→17 主链路 | CPU tiny ~35s；T4 `cloud_smoke` 105s；**T4 `cloud` 全量 1017s** | ✅ 三档均实测 |
| 断点续跑 | 中断后不重复 | 量化失败后重跑，前 3 阶段被跳过 | ✅ |
| 报告 | 曲线/表格/设备/耗时/seed | `report.md` 自动生成 | ✅ |
| 扩展 | 至少一个 18/19/20/21/22 | Step 19 RoPE PPL 对比（3 长度 × 3 方法） | ✅ |
| 可复现 | 固定配置与 seed | seed=42、config sha、checkpoint sha256、manifest、历史序列 | ✅（数值随设备变化，见 4b） |

---

## 9. 局限

- tiny（CPU）、`cloud_smoke` 与 `cloud` 全量（T4）都跑过，但模型规模仍只有 tiny，指标只能作管线验证，不代表模型质量。
- 同一 seed 在 CPU 与 T4 上 PPL 不一致（48.8 vs 56.0）：初始化 RNG 与内核实现随设备/版本变化，
  "复现"指同配置同流程，不是逐位一致。要逐位一致需固定初始化在 CPU 再搬运权重。
  `notebook_setup.sh` 已准备好：ModelScope A10 或 Colab/Kaggle 免费卡都能跑（自动处理 bf16），跑完把 `results/report.md` 贴回即可补真实数字。
- 对齐只做 SFT；DPO 阶段未接入（step13 的 checkpoint 目录与 step12 不同，需要另一层适配）。
- 服务探针是进程内 TestClient，不是真实端口压测；并发/尾延迟见 Step 17。
- 扩展只做了 PPL 探针，没有 needle 微调（Step 19 的完整指标在那一章）。
- 报告没有图（只有表格）；曲线可视化留给读者用 `results/pretrain/pretrain.json` 自行绘制。
