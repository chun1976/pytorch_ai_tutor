# 用硅基流动跑预训练重排（bge-reranker-v2-m3）

> 目的：在没有 GPU、也没有人工标注的情况下，用**托管 API** 验证"预训练 cross-encoder 是否能证明重排能力"。
> 本机 CUDA 不可用，API 方案不需要显存；SciFact 自带人工 qrels，样本量足够。

## 1. 准备

1. 注册 <https://cloud.siliconflow.cn>，完成实名认证（领取赠送余额）。
2. 创建 API Key：<https://cloud.siliconflow.cn/account/ak>。
3. 设置环境变量：

```bash
export SILICONFLOW_API_KEY="sk-..."
```

> 已知坑（用户实测，以控制台为准）：标注"免费"的模型在**余额为负**时也会返回 402。
> 先确认余额为正，再跑免费模型。

## 2. 模型与价格（2026-12 查自官方价格页，会变）

| 模型 | 规格 | 价格 |
|------|------|------|
| `BAAI/bge-reranker-v2-m3` | 568M，8k 上下文，多语言 | **免费** |
| `Pro/BAAI/bge-reranker-v2-m3` | 同上，优先通道 | ¥0.07 / M tokens |
| `BAAI/bge-m3` | embedding，1024 维，8k | 免费 |
| `Qwen/Qwen3-Reranker-0.6B/4B/8B` | 指令式重排 | 见价格页 |

SciFact 评测的量级：300 query × 50 候选 × 约 60 token ≈ **90 万 token**。
免费模型下成本为 0；即使走 Pro 也只有约 **¥0.06**。

## 3. 接口

```
POST https://api.siliconflow.cn/v1/rerank
Authorization: Bearer $SILICONFLOW_API_KEY
{"model": "BAAI/bge-reranker-v2-m3", "query": "...", "documents": ["..."], "top_n": 5}
```

响应：`results[].index` + `results[].relevance_score`（原始分数，可正可负；只适合同一 query 内比较）。
`bge-reranker-v2-m3` 额外支持 `max_chunks_per_doc`、`overlap_tokens`（长文档切片取最高分）。

本仓库客户端：`step21/siliconflow.py`

```bash
# 无 Key 也能验证逻辑（确定性词面打分，不是实验证据）
python siliconflow.py --mock

# 有 Key：一次探活，打印分数与延迟
python siliconflow.py --check
```

客户端行为：批大小 64、429/5xx 指数退避重试（默认 4 次）、4xx 不重试、统计 calls/documents/tokens/latency。

## 4. 跑 SciFact 对照

```bash
# 数据（约 2.8MB，proxychains 视网络情况）
curl -fsSL -o scifact.zip \
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
unzip -oq scifact.zip

# 预训练重排（无需训练；直接对 BM25 top-50 重新打分）
python scifact_rerank.py --backend sf --model BAAI/bge-reranker-v2-m3 \
    --data-dir ./scifact --out results/scifact_sf.json

# 离线对照（同一脚本，两种后端）
python scifact_rerank.py --backend mock --data-dir ./scifact --out results/scifact_mock.json
```

预期产出（与已有本地实验同口径）：

| 指标 | 说明 |
|------|------|
| baseline recall@5 / MRR | BM25 top-50 原序（SciFact：0.740 / 0.638） |
| rerank recall@5 / MRR | API 重排后同口径 |
| stats | 请求数、文档数、token、耗时 |

## 5. 结果记录规则（避免自欺）

- 必须同时报 **baseline 与 rerank**，且同一 `--pool`；
- 只报一次运行不够：至少 2 次重复看延迟波动，分数应稳定；
- 如果 SF 重排没有超过 0.740，就如实写"预训练模型在该配置下也未提升"，不要改 pool 或挑 query；
- 不允许把 mock 的结果写进结论。

## 6. 可能的坑

| 现象 | 原因 | 处理 |
|------|------|------|
| 401 | Key 错/未设置 | 检查 `SILICONFLOW_API_KEY` |
| 402 | 余额为负 | 先充值或领券把余额拉正 |
| 429 | 限流 | 客户端自动退避；仍失败则把 `batch_size` 降到 16 |
| 分数跨度很小 | bge 原始分未归一 | 只用于同一 query 内排序；需要 0–1 可做 sigmoid |
| 长文档被截断 | 8k 上下文 | 用 `max_chunks_per_doc`（官方 API 支持） |
