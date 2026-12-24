# Step 17 教程：推理与服务

> 配套代码：`step17/`　｜　运行结果：`step17/results/infer.json`、`results/bench.csv`
> 前置：Step 12（GPT 结构、RoPE、GQA）、Step 16（统一指标口径）

训练只决定模型"会不会"，推理决定模型"能不能用"。这一步把 Step 12 的 GPT 从"能 forward"推到
"能服务"：先算清显存与时间的账，再逐个把浪费掉的部分拿回来。

---

## 1. 先建立三个直觉

### 1.1 解码是"访存密集型"，不是"计算密集型"

生成第 t 个 token 时，矩阵乘的算力需求是 O(t·d²)，但要读的权重和 KV cache 也是 O(t·d)。
算术强度（FLOPs / bytes）随 batch 增大而上升，batch=1 时几乎完全被显存带宽卡住。
这解释了两件事：

- 为什么 batch 能提吞吐（同一份权重服务更多请求）；
- 为什么 KV cache 不只是省时间，还是"把 O(T²) 变成 O(T)"的显存交易。

### 1.2 prefill 与 decode 是两种负载

| 阶段 | 一次喂入 | 瓶颈 | 影响的指标 |
|------|----------|------|-----------|
| prefill | 整段 prompt（T 个 token） | 算力 | TTFT（首 token 时间） |
| decode | 1 个 token | 带宽 + 调度 | TPOT / tokens·s⁻¹ |

后面的 paged KV 解决 prefill 的显存预分配，continuous batching 解决 decode 的调度空转。

### 1.3 本章的四个数字

| 问题 | 指标 | 我们的实测（CPU） |
|------|------|------------------|
| cache 对不对 | `max|Δlogits|` | 2.44e-06（门槛 1e-4） |
| cache 值不值 | decode 加速比 | 4.12x @64 / 5.15x @96 |
| 调度值不值 | 槽位利用率、墙钟 | 100% vs 62.5%，1.32x |
| 投机值不值 | 接受率、tok/iter | 100%、6.0（k=6），1.11x |

---

## 2. KV cache：把 O(T²) 变成 O(T)

### 2.1 为什么能省

因果注意力里，第 t 个位置的输出只依赖 0..t 的 K/V。这些 K/V 一旦算过就不再变，
所以缓存下来即可；每步只需为新 token 算一份新的 q/k/v。

每层 cache 的形状：

```
(B, n_kv_heads, T, head_dim)   # K 和 V 各一份
```

显存开销公式（fp16）：

```
bytes_per_token = 2 · n_layers · n_kv_heads · head_dim · 2
```

Step 12 的配置（4 层、8 头、2 个 KV 头、head_dim=32）算出来是每 token 1 KB，
96 token 的 prompt 只占 96 KB —— 这也解释了为什么小模型上 cache 的收益主要体现在时间上。

### 2.2 实现要点（三个坑）

**(1) RoPE 的位置不能从 0 重新开始**

Step 12 的 `_apply_rope` 用 `rope_cos[..., :T, :]` 取表，默认从位置 0 开始。增量解码时新 token
的绝对位置是 `cache.length`，必须从表里切片 `start:start+T`。代码里是 `_rope_range()`。

**(2) mask 要按"绝对位置"造**

prefill 时 query 长度 T、key 长度也是 T，用下三角即可；续写时 query 长度 1、key 长度 pos+1，
必须显式构造 `tril(diagonal=pos)` 的注意力掩码。我们用统一的显式 mask 覆盖两种情形，
顺带支持了投机解码需要的"多 token + 偏移"验证前向。

**(3) 权重只能有一份**

`step17/kv_cache.py` 不复制模型参数：它按 Step 12 的模块结构（`block.norm1`、`attn.W_q`、
`block.ff`）驱动同一个 `GPT` 实例，RoPE 表也直接读 `attn.rope_cos`。这样
"加载 `sft.pt` 权重 → 用带 cache 的路径跑" 才是真正的等价性对照，而不是两个模型各跑各的。

### 2.3 等价性怎么写才算数

```python
reference = model.forward(ids)["logits"]                 # 全量前向
cache = KVCache.for_model(model)
prefill = cached_forward(model, ids[:, :split], cache)   # 前半段一次前向
decode  = [cached_forward(model, ids[:, t:t+1], cache)   # 后半段逐 token
           for t in range(split, len(ids))]
assert (torch.cat([prefill] + decode, 1) - reference).abs().max() < 1e-4
```

必须从 `split` 处**切一半**：如果整段 prefill 一次喂进去，就走回了全量前向，测不出增量路径。
测试里还额外覆盖了 `split` 之后一次喂多个 token（投机解码的验证形状）。

### 2.4 跑一下

```bash
cd step17
CUDA_VISIBLE_DEVICES="" ../.env/bin/python kv_cache.py --seq-lens 64 96 --new-tokens 32
```

```
equivalence: max|Δlogits|=2.444e-06 over 24 tokens
  seq  cached s    full s  speedup  cache KB
   64     0.054     0.221     4.12     128.0
   96     0.056     0.289     5.15     192.0
```

注意 `cached_s` 几乎不随 prompt 变长而涨，`full_s` 线性上涨 —— 这才是"每步只前向一个新 token"
的直接证据。

`sft.pt` 的 `max_seq_len=128`，所以 256 长度要用另一个 checkpoint 才测得到。为此在 Step 12 补了一个
**只服务测量**的 checkpoint（`--seq-len 320 --max-steps 40`，CPU 约 1 分钟）：

```bash
cd step17
CUDA_VISIBLE_DEVICES="" ../.env/bin/python kv_cache.py \
    --checkpoint ../step12/checkpoints/ctx320/latest.pt \
    --seq-lens 128 192 256 --new-tokens 32 --section kv_cache_ctx320
```

```
  seq  cached s    full s  speedup  cache KB
  128     0.058     0.359     6.17     256.0
  192     0.065     0.511     7.81     384.0
  256     0.073     0.679     9.26     512.0
```

加速比随上下文单调上升（4.1x @64 → 9.3x @256），因为全量前向的代价是 O(T²) 而 cache 只是 O(T)。
两个 checkpoint 的等价性误差都在 2e-06 量级，与权重大小无关 —— 这正是"测量用 checkpoint 不需要好的
语言能力"的原因：**cache 正确性与加速比只依赖结构和序列长度，不依赖训练质量**。

这个 ctx320 checkpoint（val_loss 6.12）**不进入任何评估链**，Step 13/14/16 仍然只用 `sft.pt`。

---

## 3. GQA / MQA：用共享换显存

### 3.1 一张图看懂

```
MHA:  Q1 K1 V1 | Q2 K2 V2 | Q3 K3 V3 | Q4 K4 V4      （8 头 = 8 组 KV）
GQA:  Q1 Q2 Q3 Q4 → K1 V1 | Q5..Q8 → K2 V2            （8 头 = 2 组 KV）
MQA:  Q1..Q8 → K1 V1                                  （8 头 = 1 组 KV）
```

cache 只跟 KV 头数走，于是体积比就是 `n_kv_heads / n_heads`。Step 12 用的正是 GQA（8 头 / 2 KV 头），
所以这一步不是"改造模型"，而是"把已有的结构讲清楚"。

### 3.2 两条实现路线必须等价

```python
# 路线 A：Step 12 的选择，物理复制
k = k.repeat_interleave(n_heads // n_kv_heads, dim=1)

# 路线 B：显式分组数学，不复制
qg = q.view(n_kv_heads, groups, T, head_dim)
scores = qg @ k.transpose(-1, -2) / sqrt(head_dim)
out = softmax(scores) @ v
```

`gqa_infer.check_gqa_equivalence()` 对两条路线做数值比较，实测 `max|Δ| = 2.4e-07`
（测试门槛 1e-5）。这保证了"物理复制只是为了写起来方便"，没有改变数学。

### 3.3 数字

| 变体 | KV 头 | B/token | 相对 MHA | 7B @512 token |
|------|-------|---------|----------|---------------|
| MHA | 8 | 4096 | 1.00 | 256 MiB |
| GQA | 2 | 1024 | 0.25 | 64 MiB |
| MQA | 1 | 512 | 0.125 | 8 MiB |

7B 那行是"为什么线上几乎都用 GQA"：512 token 上下文、单请求就要 256 MiB cache，
batch=32 就是 8 GiB —— 还没算权重。

**但 CPU 实测速度没有差别**（三个变体都在 620–790 tok/s，重复测量波动 ±20%，彼此没有稳定排序）。因为 4 层、d=256 的模型太小，
Python 与内存拷贝的开销盖过了带宽差异。这是一个很好的反面提醒：
**结构上的优势只有在瓶颈真的落在那个维度上时才会变成速度。**

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python gqa_infer.py --bench
```

---

## 4. Paged KV：把"预留"换成"按需"

### 4.1 问题在哪

序列长度事先不知道，且 KV tensor 一旦分配就不能搬家（attention 直接按连续内存算）。
于是最省事的做法是每请求预留 `max_seq_len`：

```
4 个请求，实际长度 8 / 20 / 33 / 48，max_len=48
naive:  4 × 48 = 192 slots
paged:  ceil(8/16)+ceil(20/16)+ceil(33/16)+ceil(48/16) = 1+2+3+3 = 9 blocks = 144 slots
```

省 25%，代价是 24.3% 的块内碎片（8 token 的请求占掉 16）。

### 4.2 block table 怎么工作

```python
position = start + t
block    = block_table[position // block_size]   # 逻辑块 → 物理块
offset   = position % block_size
pool.k[block, offset] = k_new[:, t, :]
```

- 分配：`ensure_capacity(seq, needed_tokens)` 按需追加物理块，池空时抛 `MemoryError`；
- 回收：`free(seq)` 把整张 block table 还回 free list（同一批块可被下一个请求复用）；
- 读取：`gather(seq, layer)` 按 block table 把逻辑位置映射成物理位置，拼成连续张量再送 attention。

测试验证了两件事：gather 出来的值与写入值**逐元素相等**（映射没错），回收后重新分配能正常工作
（没有泄漏）。`compare_with_contiguous()` 给出与"预留 max_len"的体积对比。

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python paged_kv.py
```

### 4.3 与 vLLM 的距离

vLLM 的 paged attention 是一整个 CUDA kernel：block 大小固定、按 block 直接算 attention、
支持 copy-on-write 的 prefix sharing、还有 swap 到 CPU 的换页策略。我们这里只有
"用 tensor 索引模拟 block table"，等价于它的**寻址逻辑**，不含 kernel、调度与换页。
教程要诚实标注这一点，否则读者会以为 paged KV 只是"多写几行索引"。

---

## 5. Continuous batching：以"步"为调度单位

### 5.1 静态 batch 浪费在哪

```
static, max_batch=4, 生成长度 [16,12,8,4]
step:   1  2  3  4  5 ... 8 ... 16
req A:  ■  ■  ■  ■  ■     ■      ■
req B:  ■  ■  ■  ■  ■     ■      □   ← 12 步后已完成，仍在占位
req C:  ■  ■  ■  ■  □     □      □
req D:  ■  ■  ■  ■  □     □      □
```

槽位利用率 62.5%，但"多算的 token"不产生任何有用输出。continuous batching 每步重排：

- 完成的请求立即退出，`free` 掉 KV；
- 等待队列里的请求立刻补位；
- 每步的 batch 大小可以不同。

实测：16 请求、4 槽位、混合长度 → 槽位利用率 100%，墙钟 0.23s → 0.17s（**1.32x**）。

### 5.2 实现：prefill 单独做，decode 一起做

这是 vLLM 在"关闭 chunked prefill"时的行为，也是本步的实现：

1. **admit**：从等待队列取请求，单独 prefill（`cached_forward`），采样第一个 token；
2. **decode**：所有活跃请求各喂 1 个 token，拼成一个 batch 前向；
3. **回收**：达到 `max_new_tokens` 或 EOS 的请求退出。

拼接的关键是**左填充 + 掩码**：

```
lengths = [5, 8, 3]      max_len = 8
pad_k[b]  → 前 (max_len - lengths[b]) 个位置填 0
visible[b] = arange(max_len+1) >= (max_len - lengths[b])
```

左填充保证每条序列的 key 都结束在同一绝对位置，于是每步的 RoPE 位置就是 `lengths` 本身；
右边对齐的话，位置会随 padding 漂移，全错。

`batched_decode()` 里还有一个容易漏的点：**新 token 的 K/V 要等到这一层算完才能拼进 cache**，
所以函数返回 `(logits, new_k, new_v)`，由调度器按请求切行、逐层 commit，再 `commit(1)` 推进长度。

### 5.3 指标怎么定义

| 指标 | 定义 | 为什么要报 |
|------|------|-----------|
| slot efficiency | 有用 token / 占用槽位 | 衡量调度浪费 |
| avg batch size | 每步活跃请求数均值 | 衡量并行度 |
| queue wait | 被接纳步 − 到达步 | 衡量排队公平性 |
| wall-clock speedup | 静态耗时 / 连续耗时 | 最终用户体验 |

只报吞吐会掩盖浪费：静态 batch 的吞吐不差，差的是"把槽位花在已完成请求上"。

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python continuous_batching.py \
    --requests 16 --max-batch 4 --compare-static
```

---

## 6. 投机解码：用便宜模型猜，用贵模型验

### 6.1 算法（贪心版）

```
重复：
  draft 连续猜 k 个 token：p1, p2, ..., pk
  target 一次前向验证 [last, p1..pk]，得到 z1..z_{k+1}
  接受最长前缀：m = 第一个 z_i != p_i 的位置
  输出 p1..pm + z_{m+1}（bonus）
```

期望收益（单 token 接受率 α 独立假设）：

```
tokens/iter = 1 + α + α² + ... + α^k
```

α=0.9、k=4 → 4.10；α=0.5、k=4 → 1.94。**接受率是唯一重要的模型指标**，加速比只是它的函数。

### 6.2 cache 回滚是这个算法的主要工程量

验证时 target 已经把 k+1 个 token 喂进了 cache，其中被拒绝的部分必须撤回。我们给 `KVCache`
加了 `truncate(length)`：按长度切片并重建 `length`。每轮结束把 target 与 draft 都截断到
"已接受前缀"，再把 `[last, p1..pm]` 重新喂回去，保证两边 cache 都满足
`cache.length == len(output) - 1` 这个不变量。

不动点检查：draft 与 target 权重完全相同时，接受率必须 100%，输出必须与 target 贪心逐 token 相同。
测试里用 `draft.load_state_dict(target.state_dict())` 做了这个断言。

### 6.3 一个真实的负结果：蒸馏数据选错，加速比反而 <1

第一次实现时，draft 用 `step12/data/train.txt` 的真实文本窗口蒸馏，教师 top-1 一致率 90.2%，
看起来不错。但实测接受率是 **0%**：

| 蒸馏数据 | top-1 一致率 | 接受率 | tok/iter | k=6 加速 |
|----------|-------------|--------|----------|----------|
| 语料文本 | 90.2% | 0.0% | 1.00 | 0.21x |
| target 自身 rollout | 100.0% | 100.0% | 6.00 | 1.11x |

原因：target 是个只训了 100 步的弱模型，它的贪心输出（大量重复 token）和真实语料分布差得很远。
draft 在语料上学得再好，一旦进入 target 的"自产上下文"就完全失配 —— 这就是 exposure bias。
解法是**用 target 自己的 rollout 做蒸馏数据**（`build_rollout_windows`）：prompt 取自语料，
续写由 target 贪心生成，draft 只在对它真正会遇到的分布上学习。

这个负结果比"加速 1.11x"更值得写进教程：投机解码的上限由数据分布决定，不是由 draft 参数量决定。

### 6.4 为什么 CPU 上只有 1.1x

理想加速是 `tokens/iter`，实际要除以"draft 前向 + 验证前向 + 回滚重放"的开销。
draft 2 层、target 4 层，k=6 时 draft 要做 6 次单 token 前向，Python 调度成本很高，
所以即使接受率 100%，也只有 1.11x。GPU 上单次 kernel 启动成本高、并行度高，这个比例通常更好看。

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python speculative.py --train-steps 500 --k 2 4 6
```

---

## 7. 服务：把上面所有东西接一根 HTTP 线

### 7.1 设计取舍

```python
@app.post("/generate")
def generate(request: GenerateRequest) -> dict:
    ...
```

- 同步函数 → FastAPI 丢到线程池执行；模型前向放在 `threading.Lock` 里，避免多线程同时改 cache。
- 单进程、单模型、单锁：这就是 CPU 上能诚实交付的形态，GIL 会限制并行度。
- 参数校验分两层：`pydantic` 管类型与范围（422），引擎管语义（prompt + max_new 超过
  `max_seq_len` → 400）。两层都要有测试。
- 返回体里带上 `ttft_ms`、`latency_ms`、`tokens_per_s`，压测脚本直接消费，不用客户端瞎猜。

### 7.2 压测结果怎么读

| 并发 | TTFT p95 | 延迟 p95 | 吞吐 |
|------|----------|----------|------|
| 1 | 5.05 ms | 72 ms | 450 tok/s |
| 2 | 6.39 ms | 151 ms | 447 tok/s |
| 4 | 6.30 ms | 295 ms | 447 tok/s |
| 8 | 6.96 ms | 634 ms | 428 tok/s |

- **TTFT 几乎不动**：prompt 只有 11 个 token，prefill 太便宜。
- **吞吐封顶**：全局锁把 decode 串行化了，加并发只是让请求排队。
- **尾延迟线性增长**：这正是利特尔法则（Little's law）在排队上的表现。

结论不是"服务写得差"，而是"单进程 Python 服务的天花板在这里"。下一步要么多进程/多副本，
要么把 continuous batching 搬进服务端（Step 17 的调度器已经写好了，接上即可）。

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python server.py --port 8000
curl -s localhost:8000/health | python -m json.tool
curl -s -X POST localhost:8000/generate \
     -H 'content-type: application/json' \
     -d '{"prompt":"人工智能的发展","max_new_tokens":16,"temperature":0}'
```

---

## 8. 可选练习：ONNX 导出与 TensorRT

`torch.onnx.export` + `onnxruntime` 能验证“图导出前后 logits 一致”，但它和本章的三个核心问题
（cache 布局、调度、投机）没有交集，而且：

- CPU 上 ONNX Runtime 的收益主要来自算子融合，与 GPU 是完全不同的故事；
- TensorRT 需要 NVIDIA 环境与 engine 构建步骤，无法进入 CPU smoke；
- 真正值得比较的是 GPU 上的 kernel 融合与 paged attention 实现，那是 vLLM/SGLang 的地盘。

所以 ONNX/TensorRT 仍**不进 CPU smoke / DoD**，但保留可运行练习脚本 `export_onnx.py` 与
下面的 TensorRT GPU 练习，方便部署方向继续动手。

### 8.1 ONNX 练习（可选依赖）

```bash
cd step17
pip install onnx onnxruntime          # 仅在本地做这个可选练习时需要
# 默认 tiny random GPT（无需 checkpoint）；也可导出 step12 checkpoint
python export_onnx.py --out results/gpt_full.onnx --seq-len 16
python export_onnx.py --checkpoint ../step12/checkpoints/sft.pt \
    --out results/sft_full.onnx --seq-len 16 --json
```

脚本做三件事：

1. 把 GPT 包成 `input_ids -> logits` 的单输入单输出模块，导出 opset 17、
   `dynamic_axes` 支持动态 batch / seq；
2. 用 ONNX Runtime CPU（`CPUExecutionProvider`）加载并推理，与 PyTorch 全量前向比较
   `max|Δlogits|`（目标 <1e-4）；
3. 结果合并到 `results/infer.json` 的 `onnx` section，失败时打印缺少的依赖或错误。

注意：
- 这里导出的是**全量前向**（没有 KV cache）；带 cache 的部署导出需要把 `past_key_values`
  作为显式的图输入/输出，否则只有训练/预填充价值，不能增量解码；
- PyTorch 2.9 默认新 Dynamo exporter 需要 `onnxscript`；脚本使用 `dynamo=False`
  的 legacy TorchScript exporter 以保持最小依赖（会有 DeprecationWarning，属正常）；
- 若本机没有 `onnx`/`onnxruntime`，脚本会返回非零并提示安装命令，不影响其余章节。

### 8.2 TensorRT 练习（仅 NVIDIA GPU，非 CPU smoke）

> 状态（2026-12-24）：已在独立 venv `~/.venvs/tensorrt` 安装 **TensorRT 10.16.1.11 (cu12)** 并完成 tiny GPT 实测：
> T600 Laptop GPU / fp16 engine（792,676 B，构建 7.56s），`max|Δlogits|=1.9e-6`，
> TensorRT GPU 0.136ms vs ONNX Runtime CPU 24.7ms（仅 tiny 模型练习数字，非生产性能）。
> 复现脚本 `tensorrt_exercise.py`；engine `.plan` 不提交 git。

目标：在 T4/其它 NVIDIA GPU 上把同一个 ONNX 图编译成 TensorRT engine，验证数值一致并
比较延迟。步骤（只做练习记录，不提交 `.plan` engine，engine 与显卡/TRT 版本绑定）：

```bash
# 1) 在独立 venv 安装 TensorRT cu12（当前环境已配置：~/.venvs/tensorrt）
#    CUDA 12.6 驱动应使用 tensorrt-cu12 10.x，不要装需要 CUDA 13 的 11.x
# 2) 用 trtexec 构建 fp16 engine（动态 batch/seq 需要显式 optimization profile）
trtexec --onnx=gpt_full.onnx --saveEngine=gpt_full_fp16.plan --fp16 \
  --minShapes=input_ids:1x1 --optShapes=input_ids:1x16 --maxShapes=input_ids:1x64

# 3) 计时并记录吞吐/延迟（示例）
trtexec --loadEngine=gpt_full_fp16.plan --iterations=100 --warmUp=1000
# 本仓库实测可直接用 Python API（无需 trtexec）：
PYTHONPATH=~/.venvs/tensorrt/lib/python3.12/site-packages \
  .env/bin/python tensorrt_exercise.py --onnx /tmp/opencode/trt_tiny_gpt.onnx \
  --engine /tmp/opencode/gpt_full_fp16.plan --precision fp16 --out-json results/tensorrt.json
```

Python API 侧的最小验证思路（伪代码，按本机 TensorRT 版本补全）：

```python
import tensorrt as trt
logger = trt.Logger(trt.Logger.WARNING)
with open("gpt_full_fp16.plan", "rb") as f, trt.Runtime(logger) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())
context = engine.create_execution_context()
# 设置动态 shape（如 input_ids: 1x16），分配 device buffers，
# 将 numpy int64 input_ids 拷入，enqueueV3 / execute_async_v3 后拷回 logits
# 与 PyTorch/ONNX Runtime logits 做 max|Δ| 对比并记录 latency
```

验收要求（练习自评）：
1. 记录 `max|Δlogits|`（fp16/fp32 容差不同，需注明精度）；
2. 记录 TensorRT vs ONNX Runtime/PyTorch 的延迟与显存；
3. 说明限制：engine 不能跨 GPU/TRT 版本复用；带 KV cache 的增量推理必须把 cache
   显式导出为图输入/输出，或改用 paged KV/专用推理引擎；
4. 不把 TensorRT 结果写入 CPU smoke 或 step17 DoD；无 GPU 时只提交文档与命令。

---

## 9. 自测清单与思考题

### 9.1 自测

- [ ] 能写出 KV cache 的每 token 显存公式，并代入 Step 12 的配置算出 1 KB
- [ ] 能解释为什么增量解码必须用"绝对位置"的 RoPE 与 mask
- [ ] 能说出 GQA 的两条实现路线，以及为什么它们必须等价
- [ ] 能画出 block table 的映射，并解释内部碎片从哪来
- [ ] 能解释左填充 + 掩码为什么能让不同长度的请求共用一次前向
- [ ] 能写出投机解码的期望 tokens/iter 公式
- [ ] 能解释 exposure bias 为什么让"语料蒸馏"的 draft 接受率归零

### 9.2 思考题

1. **cache 换 batch**：显存固定时，把 batch 翻倍与把 `max_seq_len` 翻倍，哪个对吞吐更有利？
   用 `bench.py` 的曲线和 3.3 的体积表分别论证。
2. **chunked prefill**：把长 prompt 切成 chunk 混进 decode 步，会改变 TTFT 与 TPOT 的权衡吗？
   在 `continuous_batching.py` 上怎么改？需要新增哪个指标？
3. **prefix sharing**：同一个 system prompt 被 100 个请求复用，block table 层面怎么共享？
   需要 copy-on-write 吗？回收时引用计数怎么算？
4. **采样的投机解码**：贪心版接受条件是 `argmax` 相等；采样版应该用什么接受概率才保证
   输出分布不变？接受率会升高还是降低？
5. **服务扩展**：把 `ContinuousBatcher` 接进 FastAPI（请求进队列、后台线程按步推进），
   并发 8 的尾延迟会变成什么样？瓶颈从 GIL 转移到哪里？
6. **量化 × 推理**：Step 15 的 int8/NF4 权重配 Step 17 的 cache，哪一部分该量化、哪一部分不该？
   给出显存账与精度风险的判断。
