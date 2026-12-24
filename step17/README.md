# Step 17：推理与服务

> **状态**：✅ v1 已实现（KV cache / GQA / paged KV / 连续批处理 / 投机解码 / FastAPI + 压测）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 17
> **依赖**：Step 12 的 GPT（RoPE + GQA）与 `checkpoints/sft.pt`；Step 16 的评估口径
> **运行设备**：训练/服务建议云端 GPU（**≥8GB 显存**）；本地 CPU 只跑 smoke 与功能验证
> **教程**：[step-17-inference.md](step-17-inference.md)

---

## 1. 这一步解决什么

训练完的模型不能直接上线，四个瓶颈依次出现：

| 瓶颈 | 表现 | 本步对策 |
|------|------|----------|
| 重复计算 | 每生成一个 token 重算整段序列，O(T²) | KV cache 增量解码 |
| KV 显存 | MHA 的 cache 随头数线性膨胀 | GQA / MQA 对比（Step 12 本身是 GQA） |
| 显存碎片 | 每请求预分配 `max_seq_len`，长尾浪费严重 | paged KV + block table |
| 调度浪费 | 静态 batch 等最慢的请求，短请求空转 | continuous batching |
| 串行生成 | 一次一个 token，GPU 空转 | 投机解码（draft + 目标验证） |
| 没有接口 | 只能命令行跑 | FastAPI `/generate` + 压测 |

---

## 2. 目录与模块

```
step17/
├── kv_cache.py            # KVCache + 增量前向 + 等价性/加速比
├── gqa_infer.py           # MHA/GQA/MQA cache 体积 + 解码实测
├── paged_kv.py            # BlockAllocator + PagedKVPool（纯 tensor 模拟）
├── continuous_batching.py # 每步调度器 + 左填充 batched decode + 静态基线
├── speculative.py         # 2 层 draft 蒸馏 + 贪心验证 + 接受率
├── server.py              # FastAPI /health /generate /stats
├── bench.py               # uvicorn 线程内启动 + 并发压测 → CSV
├── export_onnx.py         # 可选练习：全量前向 ONNX 导出 + ONNX Runtime 对比
├── tensorrt_exercise.py   # 可选练习：ONNX → TensorRT engine + GPU logits/延迟对比
├── requirements.txt       # torch / numpy / fastapi / uvicorn / httpx（ONNX 依赖可选）
├── results/               # infer.json、bench.csv（生成物）
└── step-17-inference.md   # 中文教程
```

**关键决策**：带 cache 的 decoder 写在 `step17/`，**不修改** `step12/model.py`；Step 12 的全量前向
始终是参考实现，靠 `max|Δlogits| < 1e-4` 约束两份代码不许分叉。理由见
[docs/adr/0001-step17-self-contained-inference.md](../docs/adr/0001-step17-self-contained-inference.md)。

---

## 3. 实测结果（CPU，单线程，`step12/checkpoints/sft.pt`）

模型：d_model=256、8 头、2 个 KV 头（GQA）、4 层、vocab 1114。

### 3.1 KV cache

`sft.pt`（`max_seq_len=128`）：

| 项 | 值 |
|----|----|
| 与全量前向的等价性 | `max|Δlogits| = 2.44e-06`（24 token） |
| 解码加速 @ prompt=64, new=32 | **4.12x**（0.054s vs 0.221s） |
| 解码加速 @ prompt=96, new=32 | **5.15x**（0.056s vs 0.289s） |
| cache 占用 @ 96 token | 192 KB |

`ctx320`（`step12/checkpoints/ctx320/latest.pt`，`max_seq_len=320`，**仅用于长上下文速度测量**）：

| 项 | 值 |
|----|----|
| 与全量前向的等价性 | `max|Δlogits| = 2.28e-06`（24 token） |
| 解码加速 @ prompt=128 | **6.17x** |
| 解码加速 @ prompt=192 | **7.81x** |
| 解码加速 @ prompt=256, new=32 | **9.26x**（0.073s vs 0.679s） |
| cache 占用 @ 256 token | 512 KB |

> `ctx320` 只训了 40 步（val_loss 6.12，ppl 455.9），**质量不可用**，也不进入 Step 13/14/16 的任何
> 评估链；它存在的唯一目的就是让 256 token 上下文的加速比可测。复现命令：
>
> ```bash
> cd step12 && ../.env/bin/python train_pretrain.py --preset tiny --seq-len 320 \
>     --max-steps 40 --batch-size 4 --grad-accum 2 --device cpu \
>     --checkpoint-dir checkpoints/ctx320 --results-dir results/ctx320
> cd step17 && ../.env/bin/python kv_cache.py \
>     --checkpoint ../step12/checkpoints/ctx320/latest.pt \
>     --seq-lens 128 192 256 --section kv_cache_ctx320
> ```

### 3.2 MHA / GQA / MQA

| 变体 | KV 头数 | B/token | 相对 MHA | 7B 模型 @512 token |
|------|---------|---------|----------|--------------------|
| MHA | 8 | 4096 | 1.00 | 256 MiB |
| GQA | 2 | 1024 | 0.25 | 64 MiB |
| MQA | 1 | 512 | 0.125 | 8 MiB |

`repeat_interleave` 与显式分组数学的差异 `max|Δ| = 2.4e-07`。

CPU 实测解码速度三个变体都落在 620–790 tok/s（重复测量波动约 ±20%，彼此没有稳定排序）：**这个模型太小，带宽差异被 Python 开销淹没**。
cache 体积的结论只在参数量足够大时才会转化成速度。

### 3.3 Paged KV

16 blocks × 16 slots，4 条不同长度序列：

| 指标 | 值 |
|------|----|
| block 利用率 | 9/16（56.2%） |
| 相对"每请求预留 max_len"节省 | 25.0% |
| block 内部碎片 | 24.3% |
| gather 还原写入值 | 逐元素相等（测试覆盖） |

### 3.4 Continuous batching

16 个请求、`max_batch=4`、生成长度 16/12/8/4 混合：

| 策略 | 吞吐 | 槽位利用率 | 墙钟 |
|------|------|-----------|------|
| continuous | 923.7 tok/s | 100.0% | 0.17s |
| static（固定分组跑满最长） | 698.9 tok/s | 62.5% | 0.23s |

→ **1.32x**。平均排队等待 13.5 步，说明"边完成边补位"确实发生了。

### 3.5 投机解码

draft：2 层、1,695,488 参数，硬蒸馏（对齐 target 的 argmax）。

| 蒸馏数据 | 教师 top-1 一致率 | 接受率 | tok/iter | k=6 加速 |
|----------|------------------|--------|----------|----------|
| 语料文本窗口 | 90.2% | **0.0%** | 1.00 | 0.21x |
| target 自身 rollout | 100.0% | **100.0%** | 6.00 | **1.11x** |

负结果值得保留：只用真实语料蒸馏，draft 在 target 自己生成的上下文上完全失配（exposure bias），
接受率归零、比不加投机还慢。必须用 target 的 rollout 做蒸馏数据。

### 3.6 服务压测

`max_new_tokens=32`、每档 20 个请求：

| 并发 | TTFT p50 / p95 | 延迟 p95 | 吞吐 |
|------|---------------|----------|------|
| 1 | 4.84 / 5.05 ms | 72 ms | 450 tok/s |
| 2 | 5.89 / 6.39 ms | 151 ms | 447 tok/s |
| 4 | 5.77 / 6.30 ms | 295 ms | 447 tok/s |
| 8 | 5.86 / 6.96 ms | 634 ms | 428 tok/s |

TTFT 持平、吞吐封顶、尾延迟随并发线性增长 —— 这是**单进程 + GIL + 全局锁**的必然形状，
不是 bug。要真正扩展并发需要多进程/多副本或把 batch 调度做进服务端（continuous batching）。

---

## 4. 运行方式

```bash
cd step17 && source ../.env/bin/activate
export CUDA_VISIBLE_DEVICES=""   # 本机 cuDNN 损坏，强制 CPU

# KV cache 等价性 + 加速比（sft.pt，ctx ≤128）
python kv_cache.py --seq-lens 64 96 --new-tokens 32

# KV cache 加速比（ctx320 测量用 checkpoint，可测到 256）
python kv_cache.py --checkpoint ../step12/checkpoints/ctx320/latest.pt \
    --seq-lens 128 192 256 --section kv_cache_ctx320

# MHA/GQA/MQA 体积与实测
python gqa_infer.py --bench

# paged KV 模拟
python paged_kv.py

# 连续批处理 vs 静态批处理
python continuous_batching.py --requests 16 --max-batch 4 --compare-static

# 投机解码（约 100s：两份 draft 各 500 步蒸馏）
python speculative.py --train-steps 500 --k 2 4 6

# 起服务 + 压测
python server.py --port 8000
python bench.py --concurrency 1 2 4 8 --requests 20

# 可选练习：ONNX 导出 + ONNX Runtime 对比（需 pip install onnx onnxruntime）
python export_onnx.py --out results/gpt_full.onnx --seq-len 16
```

所有脚本都支持 `--json`，结果写入 `results/infer.json`（按 section 合并）与 `results/bench.csv`。
可选 ONNX/TensorRT 练习说明见 `step-17-inference.md` 第 8 节；默认 tiny GPT 无需 checkpoint。

---

## 5. 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step17_infer.py -q
# 31 passed（含 1 项可选 ONNX 导出测试；未安装 onnx/onnxruntime 时该项 skip）
```

覆盖：cache 等价性（prefill / 逐 token / 多 token 偏移验证）、`truncate` 回滚、超长拒绝、
GQA 分组数学、paged 分配/回收/复用/越界、batched decode 与单请求一致、调度动态进出、
投机解码接受与拒绝路径、HTTP 正常/参数非法/超长/健康检查、CSV/百分位工具。

---

## 6. 验收对照

| 指标 | 目标 | 实测 | 结论 |
|------|------|------|------|
| KV cache 等价性 | `< 1e-4` | 2.44e-06 | ✅ |
| 解码加速 | seq=256 ≥ 2x | **9.26x**（`ctx320` 测量用 checkpoint）；`sft.pt` 上 4.12x @64 | ✅ |
| GQA cache | 报告比例 | 1 : 0.25 : 0.125 | ✅ |
| Paged KV | 映射测试全绿 | 全绿 | ✅ |
| Continuous batching | 吞吐高于静态 | 1.32x，槽位 100% vs 62.5% | ✅ |
| 投机解码 | 报告接受率与加速比 | rollout 100% / 1.11x；corpus 0%（负结果） | ✅ |
| 服务 | 200 + p95 可复现 | 见 3.6 | ✅ |
| ONNX（可选练习） | onnxruntime 一致 | `export_onnx.py` 全量前向练习（可选依赖，不进 CPU smoke） | ✅ tiny GPT `max|Δlogits|≈1.3e-6` |
| TensorRT（可选练习） | GPU 练习步骤 | 已实测：TensorRT 10.16.1.11 / T600 / fp16，max|Δlogits| 1.9e-6，GPU 0.136ms vs ORT CPU 24.7ms（tiny GPT，非生产性能） | ✅ 可选 |

---

## 7. 局限

- 解码加速在 GPU 上应重新测；CPU 数字受 Python 与内存拷贝影响，只能看趋势。
- paged KV 是 block table 模拟，没有 CUDA kernel、没有真实碎片整理。
- 连续批处理每次 decode 仍在 Python 里拼 padding 张量，batch 越大开销越明显。
- 投机解码只做贪心；采样版本需要拒绝采样，接受率会低于 100%。
- 服务单进程单模型、全局锁；bench 的并发曲线就是 GIL 的形状。
- ONNX/TensorRT 为可选练习：`export_onnx.py` 导出全量前向并与 ONNX Runtime 对比
  （tiny GPT `max|Δlogits|≈1.3e-6`）；`tensorrt_exercise.py` 已在独立 venv
  `~/.venvs/tensorrt`（TensorRT 10.16.1.11）实测 tiny GPT fp16 engine：
  `max|Δlogits|≈1.9e-6`、GPU 0.136ms vs ORT CPU 24.7ms；engine 不提交 git；均不进 CPU smoke / DoD。

---

## 8. 多硬件部署（Mini PC / Mac Studio / DGX Spark）

同一套 Agent + 记忆服务可以部署在三种本地硬件：

| 设备 | 推荐模型 | 运行时 | 记忆后端 |
|------|----------|--------|----------|
| Mini PC | 7B–14B Q4 | llama.cpp / Ollama | SQLite + sqlite-vec |
| Mac Studio | 7B–70B 4bit | MLX / llama.cpp (Metal) | SQLite / LanceDB |
| DGX Spark | 7B–120B 量化 | vLLM / llama.cpp (CUDA) | Postgres+pgvector / Qdrant |

完整拓扑、systemd/launchd 配置、记忆服务接口与基准协议见
**[docs/guides/deployment-hardware.md](../docs/guides/deployment-hardware.md)**。

---

## 9. DoD

- [x] 所有入口 `--help` 正常
- [x] CPU smoke < 5 分钟（不含服务压测；实测约 2 分钟）
- [x] `results/infer.json`、`results/bench.csv`
- [x] 教程覆盖原理、代码走读、命令、预期输出、思考题
- [x] `tests/test_step17_infer.py` 通过（31 项，含 1 项可选 ONNX 测试）
- [x] 根 `README.md` / `AGENTS.md` 登记
