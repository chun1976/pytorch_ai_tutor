# 多硬件部署：Mini PC / Mac Studio / DGX Spark（LLM + Agent 记忆体）

> 适用课程：Step 17（推理与服务）、Step 22（Agent 记忆）
> 目标：同一套 Agent 代码，在三种本地硬件上部署「OpenAI 兼容 LLM 服务 + 记忆服务」
> 原则：全部本地可跑、可观测、可备份；不依赖云 API

---

## 1. 总体拓扑

```
┌──────────────────────────────────────────────────────────┐
│                    Agent Orchestrator                    │
│  (Step 22: agent_core / policy_agent / memory manager)   │
└───────────────┬───────────────────────┬──────────────────┘
                │ OpenAI API            │ HTTP
                ▼                       ▼
┌───────────────────────────┐  ┌───────────────────────────┐
│ LLM Server                │  │ Memory Service            │
│ llama.cpp / MLX / vLLM    │  │ FastAPI + SQLite/向量库   │
│ :8080 / :8000             │  │ :8090                     │
└───────────────────────────┘  └───────────┬───────────────┘
                                           │
                                 ┌─────────▼─────────┐
                                 │ memory.db (SQLite)│
                                 │ + vector index    │
                                 │ + traces.jsonl    │
                                 └───────────────────┘
```

三个组件都跑在本机；Agent 只通过 HTTP 访问，便于替换硬件。

---

## 2. 硬件与模型选择

| 设备 | 典型内存 | 推荐模型（量化） | 推理运行时 | 记忆后端 | 适用场景 |
|------|----------|------------------|------------|----------|----------|
| **Mini PC**（x86，Ryzen AI Max / NUC） | 32–128 GB DDR5 | 7B–14B Q4_K_M | llama.cpp / Ollama（CPU/iGPU） | SQLite + LanceDB | 个人助手、小团队、低功耗常开 |
| **Mac Studio**（M2/M3 Ultra） | 64–512 GB 统一内存 | 7B–70B 4bit；大内存可跑 120B 低比特 | MLX / llama.cpp（Metal） | SQLite + LanceDB / Chroma | 开发、创作、单机大模型 |
| **DGX Spark**（GB10，128GB 统一内存） | 128 GB | 7B–120B（AWQ/GPTQ/GGUF） | vLLM / llama.cpp（CUDA） | Postgres + pgvector / Qdrant | 团队 Agent、长上下文、多并发 |

> 以上是「能跑」的量级，不是性能承诺；tokens/s 必须用第 7 节的基准脚本实测。

### 模型建议

- **对话/Agent 主模型**：Qwen2.5-7B/14B/32B-Instruct、Llama-3.1-8B/70B-Instruct
- **Embedding**：bge-m3、bge-small-zh（CPU 可跑）
- **Reranker（可选）**：bge-reranker-v2-m3
- **量化**：GGUF Q4_K_M（llama.cpp）、MLX 4bit（Apple）、AWQ/GPTQ（vLLM）

---

## 3. Mini PC 部署

**系统**：Ubuntu 24.04（推荐）或 Windows + WSL2

```bash
# 1) 编译 llama.cpp（CPU 或 CUDA/ROCm 按显卡选择）
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_NATIVE=ON
cmake --build build -j

# 2) 启动 OpenAI 兼容服务
./build/bin/llama-server \
  -m models/qwen2.5-7b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -ngl 0 --jinja

# 3) 验证
curl -s http://127.0.0.1:8080/v1/models | head
```

**系统服务（systemd）**：`/etc/systemd/system/llm.service`

```ini
[Unit]
Description=llama.cpp server
After=network.target
[Service]
User=llm
ExecStart=/opt/llama.cpp/build/bin/llama-server -m /opt/models/qwen2.5-7b-q4.gguf --host 127.0.0.1 --port 8080 -c 8192
Restart=always
[Install]
WantedBy=multi-user.target
```

**记忆体**：SQLite + `sqlite-vec`（嵌入式，无额外服务）；轨迹用 JSONL 追加。

---

## 4. Mac Studio 部署

**运行时二选一**：

```bash
# A. llama.cpp（Metal）
brew install llama.cpp
llama-server -m models/qwen2.5-14b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -c 8192 -ngl 99

# B. MLX（Apple Silicon 原生，4bit）
pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen2.5-14B-Instruct-4bit --port 8080
```

**开机自启（launchd）**：`~/Library/LaunchAgents/com.local.llm.plist`

```xml
<key>ProgramArguments</key>
<array>
  <string>/opt/homebrew/bin/llama-server</string>
  <string>-m</string><string>/Users/me/models/qwen.gguf</string>
  <string>--port</string><string>8080</string>
</array>
<key>RunAtLoad</key><true/>
<key>KeepAlive</key><true/>
```

**记忆体**：优先 SQLite + `sqlite-vec`；数据量大时用 LanceDB。
**注意**：统一内存由 CPU/GPU 共享，模型常驻会压缩系统可用内存；建议给 Agent 留 16–32GB。

---

## 5. DGX Spark 部署

**系统**：NVIDIA DGX OS（Ubuntu arm64）+ CUDA

```bash
# 方案 A：vLLM（高并发，OpenAI 兼容）
pip install vllm
vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 16384 --gpu-memory-utilization 0.85

# 方案 B：llama.cpp CUDA
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
./build/bin/llama-server -m models/qwen2.5-32b-q4.gguf --port 8080 -ngl 99 -c 16384
```

**记忆体**：Postgres + pgvector（多用户/并发）或 Qdrant（独立向量服务）。

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

**系统服务**：用 systemd 托管 vLLM；`Restart=always`，日志进 journald。
**注意**：GB10 是 arm64 + 统一内存，部分 CUDA 轮子需要 aarch64 版本或源码编译。

---

## 6. Agent 记忆体服务

### 6.1 数据模型（SQLite 示例）

```sql
CREATE TABLE memories (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  kind TEXT NOT NULL,           -- working/episodic/semantic/procedural
  text TEXT NOT NULL,
  embedding BLOB,               -- float32 或 sqlite-vec 索引
  confidence REAL DEFAULT 0.5,
  provenance TEXT,              -- doc_id / trace_id
  version INTEGER DEFAULT 1,
  created_at INTEGER,
  ttl INTEGER,                  -- 过期时间，NULL 表示永久
  deleted INTEGER DEFAULT 0
);
CREATE INDEX idx_mem_user_kind ON memories(user_id, kind);
```

### 6.2 HTTP 接口（FastAPI）

| 方法 | 路径 | 作用 |
|------|------|------|
| POST | `/memory/write` | 写入（去重、置信度、provenance） |
| POST | `/memory/search` | 混合检索（BM25 + 向量） |
| POST | `/memory/consolidate` | 摘要/合并/降噪 |
| DELETE | `/memory/{id}` | 软删除（用户可撤销） |
| POST | `/memory/forget` | TTL/容量淘汰 |
| GET | `/memory/export` | 导出（可迁移到另一台设备） |

### 6.3 三种设备的记忆后端

| 设备 | 推荐 | 理由 |
|------|------|------|
| Mini PC | SQLite + sqlite-vec | 零运维、单文件、易备份 |
| Mac Studio | SQLite/LanceDB | 本地文件、Metal 友好 |
| DGX Spark | Postgres + pgvector / Qdrant | 多用户、并发、可扩容 |

### 6.4 安全与隐私

- 只监听 `127.0.0.1`，通过反向代理暴露时加 Token
- 敏感字段脱敏；提供「查看/删除我的记忆」接口
- 备份：`memory.db` + `traces.jsonl` 定时快照；迁移时带 schema 版本
- 多用户：`user_id` 隔离；共享记忆用命名空间 + 显式授权

---

## 7. 基准测试协议

每台设备至少记录：

| 指标 | 方法 |
|------|------|
| TTFT | 固定 prompt，测首 token 延迟 |
| tokens/s | 生成 256 token，取平均 |
| 记忆写入延迟 | 100 条写入 P50/P95 |
| 记忆检索延迟 | top-5 检索 P50/P95 |
| recall@5 | 固定 QA 集 |
| 常驻内存 | `ps`/`nvidia-smi`/活动监视器 |

脚本建议放在 `step17/bench.py` 与 `step22/agent_eval.py`，结果写 `results/*.json`。

---

## 8. 部署检查清单

- [ ] 模型量化文件校验（sha256）
- [ ] LLM 服务 `/v1/models` 与 `/v1/chat/completions` 可用
- [ ] 记忆服务写入→检索→删除闭环
- [ ] Agent 能同时调用 LLM + 记忆 + 工具
- [ ] 重启机器后服务自启、记忆持久
- [ ] 备份/恢复演练
- [ ] 仅本地监听 + Token（如需局域网访问）
- [ ] 记录设备型号、内存、量化格式、tokens/s

---

## 9. 选型建议

| 需求 | 推荐 |
|------|------|
| 低功耗常开、个人助手 | Mini PC + 7B/14B Q4 |
| 单机开发、较大模型、静音 | Mac Studio + 14B–70B 4bit |
| 团队并发、长上下文、Agent 记忆服务 | DGX Spark + vLLM + pgvector/Qdrant |

> 三者都可以只跑「LLM 服务 + 记忆服务」，Agent 代码不变；差异只在运行时、量化格式与记忆后端。
