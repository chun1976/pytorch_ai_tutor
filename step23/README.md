# Step 23：Capstone（端到端 mini-LLM）

> **状态**：✅ v1 已实现（pipeline 阶段编排 + report 自动生成；tiny 档 CPU 跑通，cloud 档同代码）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 23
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
| `run_manifest.json` | 平台、GPU 型号、显存、算力等级、torch/cuda 版本、git commit、config hash、起止时间、退出码 |
| `handoff/step23_handoff.zip` | report.md + 全部 stage json + 预测曲线 + **日志 + manifest** |

`run_and_record.sh` 用 `tee` 记录整段输出，因此 **GPU 检查失败也会留下日志与 manifest**（`exit_code` 非 0），
不会出现"跑挂了但没证据"。

### 预期耗时与自检（估算，非实测）

**结论先放**：capstone 的 tiny 模型只有约 3.1M 参数，GPU 上瓶颈是"进程启动 + 数据加载"，
不是算力。所以 A10 和 A100 的差距不会很大。

| 档位 | pretrain tokens | A10 24G | A100 40/80G |
|---|---|---|---|
| `cloud_smoke`（400 步 × 16 × 256） | 1.64M | **1.5–3 分钟** | **1.2–2.5 分钟** |
| `cloud`（2000 步 × 16 × 512） | 16.4M | **3–6 分钟** | **2.5–5 分钟** |

推导（可复核，不是拍脑袋）：

```
每 token 计算量 ≈ 6 × N = 6 × 3.1e6 ≈ 1.9e7 FLOP
cloud_smoke: 1.64e6 token × 1.9e7 ≈ 3.1e13 FLOP = 31 TFLOP
A10 bf16 峰值 125 TFLOPS，小模型实际 MFU 3–8% → 3.8–10 TFLOPS
  → 纯计算 3–8 秒；其余全是 4 个 stage 的 python/torch 启动与数据加载（20–80 秒）
```

本机 CPU 实测（i7-11800H，`tiny.yaml` 80 步）：**中位 8.5k tok/s**，
对应有效算力约 1.6e11 FLOP/s。GPU 正常应达到 **≥5 万 tok/s**（A10 bf16），
若日志里的 `tokens_per_sec` 仍停在 8–10k，说明实际还在 CPU 上跑或 bf16 被关掉了。

跑完后这些数字会被真实值替代：`results/report.md` 的 **## 0. 运行证据** 一节会列出
设备型号、驱动、显存峰值、GPU 利用率、git commit、config hash 与每阶段起止时间。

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
| 端到端 | 单卡跑通 12→17 主链路 | CPU tiny 全链路 ~35s | ✅（GPU 档同代码，未在本机执行） |
| 断点续跑 | 中断后不重复 | 量化失败后重跑，前 3 阶段被跳过 | ✅ |
| 报告 | 曲线/表格/设备/耗时/seed | `report.md` 自动生成 | ✅ |
| 扩展 | 至少一个 18/19/20/21/22 | Step 19 RoPE PPL 对比（3 长度 × 3 方法） | ✅ |
| 可复现 | 固定配置与 seed | seed=42，状态与阶段 JSON 留痕 | ✅ |

---

## 9. 局限

- 只跑了 tiny（CPU）：模型质量与云端不可比；cloud 配置**未在 GPU 上实测**（本机无 GPU）。
  `notebook_setup.sh` 已准备好：ModelScope A10 或 Colab/Kaggle 免费卡都能跑（自动处理 bf16），跑完把 `results/report.md` 贴回即可补真实数字。
- 对齐只做 SFT；DPO 阶段未接入（step13 的 checkpoint 目录与 step12 不同，需要另一层适配）。
- 服务探针是进程内 TestClient，不是真实端口压测；并发/尾延迟见 Step 17。
- 扩展只做了 PPL 探针，没有 needle 微调（Step 19 的完整指标在那一章）。
- 报告没有图（只有表格）；曲线可视化留给读者用 `results/pretrain/pretrain.json` 自行绘制。
