# Step 23 教程：把 12→17 串成一条可复现的流水线

> 配套代码：`step23/`　｜　报告：`results/report.md`
> 前置：Step 12（预训练/SFT）、Step 15（量化工具）、Step 17（服务）、Step 19（长上下文）

前面每一步都能独立跑，但"都能跑"不等于"能串起来"。Capstone 的价值在于暴露接口错位、
产物缺失、口径漂移，并把它们固定成一条可以重跑的命令。

---

## 1. 阶段契约：每个阶段只做一件事

```python
STAGE_FUNCS = {
    "prepare": 校验资产 → 指纹,
    "pretrain": step12 预训练 → latest.pt,
    "sft": 从 pretrain 微调 → sft.pt,
    "quant": int8 PTQ → ptq.json,
    "eval": 同一权重 → lm_ppl,
    "serve": 进程内服务探针 → 延迟,
    "extension": RoPE 扩展 → PPL 对比,
}
```

每个阶段返回一个 dict，pipeline 统一补上 `device/platform/seconds` 后写入 `results/<stage>.json`。
这样报告只依赖文件，不依赖运行内存——中断后仍能出报告。

---

## 2. 断点：状态 + 产物，两个都要

```python
def should_skip(name, state, results, force):
    return (not force) and name in state["completed"] and (results / f"{name}.json").exists()
```

只检查状态会骗人：有人删了 `sft.pt`，状态还说完成。只检查产物也会骗人：上次跑到一半失败，
文件已经写了一半。**两个条件同时满足**才跳过。

`state.json` 还记录 `config_hash`：配置变了但旧产物还在时，pipeline 会警告而不是静默复用。

---

## 3. 集成时踩到的真问题

Step 15 的 `quantize_ptq.py` 期待的是 Step 13/14 的模型：

| 项 | Step 15 期待 | Step 12 实际 |
|---|---|---|
| 权重键 | `model_state_dict` | `model` |
| 配置键 | `model_config` | `config` |
| 模型类 | `DecoderOnlyLM` | `GPT` |

第一次串直接 `KeyError: 'model_state_dict'`。处理方式不是"改 step15 适配所有模型"，
而是在 capstone 里写 `quant_gpt.py`：**复用 step15 的 `QuantLinear` 与 `model_size_mb`**，
对 Step 12 GPT 做同样的 per-channel int8。这样 step15 的语义不变，capstone 也不用假装兼容。

> 结论写进报告，而不是悄悄绕过：**每一步能跑 ≠ 每一步能串**。

---

## 4. 报告：对缺失字段容错

`capstone_report.py` 的每一节都从 `results/*.json` 读，读不到就写"缺失"，不抛异常。
原因很实际：capstone 经常只跑一半（缺 GPU、超时、量化失败），
报告仍要能告诉别人"哪一步没跑、已经跑出了什么"。

tiny 的报告长这样（节选）：

```
| 阶段 | 状态 | 耗时 s |
| quant | ok | 1.6 |
| eval  | ok | 1.2 |

## 4. 量化（int8 PTQ）
PPL fp32 187.8949 → int8 187.8724，压缩 3.94x
```

---

## 5. 扩展：为什么选 RoPE PPL 探针

Step 19 的完整指标需要 needle 微调（约 15 分钟）。Capstone 的时间预算不允许每个扩展都重跑，
所以扩展只做**同一权重、只换 RoPE 表**的 PPL 探针：

| seq_len | raw | pi | ntk |
|---|---|---|---|
| 128 | 4.422 | 4.422 | 4.422 |
| 256 | 4.4416 | 4.4338 | 4.4411 |
| 512 | 5.3267 | 5.3127 | 5.3186 |

结论很克制：在这条 tiny 模型上，PI 在 512 处只比 raw 低 0.014 PPL，NTK 低 0.008。
**扩展是否值得，要看完整任务指标（Step 19），不能靠 PPL 下结论**——报告里明确写了这一句。

---

## 6. dry-run 与云端

`--dry-run` 打印每一步的真实命令，不创建任何产物（测试里验证了 checkpoint/result 目录都不出现）。
它解决两个问题：

1. 云端按 CPU 跑一遍命令，先看时长与磁盘；
2. CI 里可以不训练就检查编排是否完整。

云端只需换配置：

```bash
python pipeline.py --config configs/cloud.yaml --device cuda
```

`cloud.yaml` 把步数、seq_len、batch 调大，并把 `bf16: true` 传给 step12 的预训练脚本。
本机没有可用 GPU，这一档**未验证**——README 里如实标注。

### 每次运行都要留下证据

`run_and_record.sh` 把整段输出 `tee` 到 `results/logs/`，并且：

- 每个 stage 的**子进程 stdout/stderr 完整落盘**（`stage_pretrain.log` 等），
  而不是只留最后 400 字符；
- 记录 `started_at` / `finished_at`、wall 时间、**CPU 时间**（`cpu_seconds`，可看出是单线程还是多核）；
- `nvidia-smi` 每 2 秒采样，写入 `*_gpu.csv`，manifest 汇总峰值显存与利用率；
- `run_manifest.json` 记下平台、GPU 型号、算力等级、驱动、torch/cuda、git commit、config hash、退出码；
- `report.md` 增加 **## 0. 运行证据** 一节，把上述事实摆在数字前面。

也就是说，"这组 PPL 是在哪台机器、哪个 commit、哪份配置上跑出来的"是报告的一部分，
不是脚注。没有 `run_manifest.json` 时该节会明确写"无法核对"，而不是留空。

### 可复现：预期窗口自动比对

要让别人复现，光有输出还不够——得能一眼看出"这次跑得对不对"。
`expectations.py` 用配置本身推算窗口：

```
tokens = steps × batch × seq × grad_accum        # step12 的有效 batch
计算量 ≈ tokens × 6 × N                          # N = 3.1M（tiny）
吞吐窗口 = 设备峰值 × MFU 2–10% / (6N)
总耗时窗口 = tokens / 吞吐 + 30–120s 固定开销
```

判定分两层：**硬门**要求吞吐 ≥ 5× CPU 基线（约 42.5k tok/s），低于即失败——这是"假 GPU"
的唯一可靠信号；宽窗口只作参考。实测值**不**回填成预期，而是追加到
`results/measured_history.jsonl`，报告给出"同档位中位 vs 本次"。
（决策理由见 `docs/adr/0002-expectation-windows-vs-measured-history.md`。）

跑完之后 `report.md` 的 **## 8. 实测 vs 预期** 会逐项判定（符合 / 偏低 / 偏高 / 缺失），
超出窗口时直接点名并提示排查方向。最有用的一条是**吞吐**：如果 GPU 上的
`tokens_per_sec` 与 CPU 基线（约 8.5k）同量级，判定为"偏低"——这能抓出"悄悄退回 CPU 跑"
或"bf16 被关闭"这类绿灯下的故障。

### Kaggle 全自动

`step23/kaggle/` 是一套无交互驱动：`push.sh` 用 `git archive HEAD` 打包已提交代码成私有 dataset，
推送 kernel（T4、开联网）并轮询状态、下载产物；`kernel.py` 在容器里复制仓库到 `/kaggle/working`
后调用 `run_and_record.sh`，因此日志、manifest、handoff zip 与手动跑完全一致。
P100（sm_60）会被 `notebook_setup.sh` 的能力检查直接拒绝，避免"GPU 起来了但 torch 跑不动"。

免费笔记本环境也能跑：ModelScope A10 支持 bf16；Colab/Kaggle 的 T4、P100 不支持，pipeline 会检测
compute capability 并自动降级；先用 `cloud_smoke.yaml`（10 分钟）验证，再换 `cloud.yaml`。
Kaggle 记得先在设置里打开 Internet；AI Studio 联网受限时用 `PIP_INDEX_URL` 指镜像源。
统一入口是 `notebook_setup.sh`（可用 `WORKDIR` 与 `PIP_INDEX_URL` 覆盖默认值）。

---

## 7. 结果

| 阶段 | 结果 |
|---|---|
| pretrain | 80 步，val 5.2958，24.7s |
| sft | 60 步，val 4.7992，4.8s |
| quant | PPL 187.89 → 187.87（Δ −0.02），3.94x |
| eval | LM PPL 187.21 |
| serve | p50 22.0ms，p95 32.3ms |
| extension | 512：raw 5.327 / pi 5.313 / ntk 5.319 |

全链路 ~35s（CPU）。**这些数字只证明管线跑通，不证明模型质量。**

---

## 8. 思考题

1. **跳过条件**：如果只检查状态、不检查产物，会发生哪种最隐蔽的失败？举一个具体场景。
2. **口径**：capstone 的 LM PPL 与 Step 16 的 completion-only PPL 不可比，报告里应该怎么写才不误导？
3. **集成**：step15 的量化器与 step12 模型键名不一致。你更倾向"改 step15 兼容"，还是"capstone 适配"？
   各自的维护成本是什么？
4. **扩展**：PPL 探针显示 PI 略优，但 Step 19 的 needle 结果显示 2k 处增益有限。两个结论冲突吗？
5. **复现**：报告里除了 seed、设备、耗时，还应该记录什么才能让别人复现失败（而不只是复现成功）？
