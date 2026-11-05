# Step 17：推理与服务

> **状态**：📝 规划中（尚未实现）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 17
> **依赖**：Step 12 的 GPT（RoPE/GQA）或 Step 11 的 SFT 模型；Step 16 的评估口径
> **运行设备**：训练/服务建议云端 GPU（**≥8GB 显存**）；本地 CPU 仅做 smoke
> **目标**：从零实现 KV cache、GQA 推理、paged KV、continuous batching、投机解码，并封装成 FastAPI 服务。

---

## 1. 为什么需要这一步

训练完的模型不能直接上线：

- 每生成一个 token 都重算整段序列 → O(T²) 浪费
- batch 内序列长度不同 → padding 浪费
- 单请求串行 → GPU 利用率低

Step 17 逐个解决这些工程问题，并给出可量化的 TTFT / tokens/s / 并发曲线。

---

## 2. 学习目标

1. 理解 KV cache 的显存-速度权衡，能手写增量解码
2. 理解 MHA / MQA / GQA 的 KV cache 大小差异
3. 实现 paged KV 的 block table（模拟 vLLM 的核心思想）
4. 实现 continuous batching 的调度循环
5. 实现 draft-target 投机解码并报告接受率
6. 用 FastAPI 暴露 `/generate` 并做压测
7. （可选）导出 ONNX / TensorRT 并验证输出一致
8. 在 Mini PC / Mac Studio / DGX Spark 上部署 LLM + 记忆服务

---

## 3. 交付物

```
step17/
├── kv_cache.py            # 单层/多层 KV cache，增量解码
├── gqa_infer.py           # MHA/MQA/GQA 的 KV 头数与 cache 大小对比
├── paged_kv.py            # block table 模拟（分配/回收/映射）
├── continuous_batching.py # 请求队列 + 动态 batch 调度
├── speculative.py         # draft model + target model 投机解码
├── server.py              # FastAPI /generate、/health
├── bench.py               # TTFT、tokens/s、并发曲线
├── export_onnx.py         # 可选：ONNX 导出与 onnxruntime 校验
├── requirements.txt       # torch / numpy；服务与导出依赖单独注明
├── step-17-inference.md   # 中文教程
└── tests/test_step17_infer.py
```

---

## 4. 实现要点

### 4.1 KV cache

- 每层缓存 `(B, n_kv_heads, T, head_dim)` 的 K/V
- 增量解码：只输入新 token，拼接 cache 后做 attention
- 验收：cache 解码与全量前向 logits 误差 < 1e-4

### 4.2 GQA

- `n_kv_heads < n_heads`，K/V 通过 `repeat_interleave` 扩展
- 报告 cache 显存：MHA vs GQA vs MQA 的比例

### 4.3 Paged KV

- 固定大小 block（如 16 token），维护 `block_table[batch, max_blocks]`
- 支持 append / free / gather；用模拟 tensor 验证映射正确

### 4.4 Continuous batching

- 请求队列 + 每步调度：新请求入 batch、完成的请求退出
- 指标：平均 batch 利用率、排队延迟、吞吐
- 简化实现允许固定 max batch，但必须演示动态进出

### 4.5 投机解码

- draft 模型（2 层）先猜 k 个 token，target 并行验证
- 报告接受率、实际加速比；CPU 上不保证加速，需如实说明

### 4.6 服务与压测

- `POST /generate`：prompt、max_new_tokens、temperature
- `bench.py`：并发 1/2/4/8，记录 TTFT、tokens/s、p95
- 可选 ONNX：`torch.onnx.export` + onnxruntime 对比 logits

---

## 5. 计划运行方式

```bash
cd step17
# KV cache 与 GQA 对比
CUDA_VISIBLE_DEVICES="" ../.env/bin/python kv_cache.py --device cpu --seq-lens 64 128 256

# continuous batching 模拟
CUDA_VISIBLE_DEVICES="" ../.env/bin/python continuous_batching.py --requests 16

# 启动服务
CUDA_VISIBLE_DEVICES="" ../.env/bin/python server.py --port 8000

# 压测
CUDA_VISIBLE_DEVICES="" ../.env/bin/python bench.py --concurrency 1 2 4 --requests 20

# 可选：ONNX 导出
CUDA_VISIBLE_DEVICES="" ../.env/bin/python export_onnx.py --check
```

---

## 6. 验收标准

| 指标 | 目标 |
|------|------|
| KV cache 等价性 | `max|Δlogits| < 1e-4` |
| 解码加速 | seq_len=256 时 ≥ 2x（相对无 cache） |
| GQA cache | 报告 MHA/GQA/MQA 的显存比例 |
| Paged KV | block 映射测试全绿 |
| Continuous batching | 吞吐高于静态 batch，队列不饿死 |
| 投机解码 | 报告接受率与加速比（允许 <1） |
| 服务 | `/generate` 返回 200，p95 延迟可复现 |
| ONNX（可选） | onnxruntime 输出与 PyTorch 一致 |

---

## 7. 测试计划

- cache 增量解码 vs 全量前向
- GQA `repeat_interleave` 形状与数值
- paged block 分配/回收/越界
- batching 调度顺序与完成回收
- 投机解码接受/拒绝路径
- FastAPI TestClient：正常请求、超长 prompt、非法参数
- ONNX 导出（若安装依赖）输出一致

---

## 8. 风险与局限

- CPU 上 KV cache 的加速比远低于 GPU，需分别报告
- paged KV 是模拟实现，不等同于 vLLM 的 CUDA kernel
- 投机解码需要 draft 模型；tiny draft 接受率可能很低
- TensorRT 依赖 NVIDIA 环境，仅作可选说明，不进入 CPU smoke
- 服务默认单进程；并发能力受 Python GIL 限制

---

## 9. 多硬件部署（Mini PC / Mac Studio / DGX Spark）

同一套 Agent + 记忆服务可以部署在三种本地硬件：

| 设备 | 推荐模型 | 运行时 | 记忆后端 |
|------|----------|--------|----------|
| Mini PC | 7B–14B Q4 | llama.cpp / Ollama | SQLite + sqlite-vec |
| Mac Studio | 7B–70B 4bit | MLX / llama.cpp (Metal) | SQLite / LanceDB |
| DGX Spark | 7B–120B 量化 | vLLM / llama.cpp (CUDA) | Postgres+pgvector / Qdrant |

完整拓扑、systemd/launchd 配置、记忆服务接口与基准协议见：
**[docs/deployment-hardware.md](../docs/deployment-hardware.md)**。

---

## 10. DoD

- [ ] 所有入口 `--help` 正常
- [ ] CPU smoke < 5 分钟（不含服务压测）
- [ ] `results/infer.json`、`results/bench.csv`
- [ ] 教程覆盖原理、代码走读、命令、预期输出、思考题
- [ ] `tests/test_step17_infer.py` 通过
- [ ] 根 `README.md` / `AGENTS.md` 登记
