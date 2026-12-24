# torch-ai-tutor - Development Guide

Instructions for AI coding assistants and developers working on the torch-ai-tutor codebase.

## What This Project Is

A **progressive PyTorch learning path** from zero to intermediate AI engineer. Eleven step-by-step modules plus one practical project (action/), designed so each step builds on the previous one. Steps 10–11 form the beginning of the **LLM track** (Scaling Laws → SFT + LoRA), with Steps 12–22 planned in `docs/plans/大模型课程规划.md`.

**Core principle:** Every step must be **runnable, verifiable, and quantifiable**. No theory without code.

---

## Project Structure

```
torch-ai-tutor/
├── AGENTS.md                  # This file — dev guide for AI assistants
├── README.md                  # User-facing project overview
├── .gitignore
├── .env/                      # Python virtual environment (do not commit)
├── step01/                    # Step 1: Simplest MLP + MNIST
│   ├── mlp_tutorial.py        # Main runnable script (argparse, 15 epochs)
│   ├── mlp_tutorial.py-explain.py  # Same logic with Chinese comments
│   ├── mlp.py                 # Standalone toy 2D demo (SGD + curve)
│   ├── step-01-mlp.md         # Tutorial
│   └── data/                  # MNIST dataset (downloaded)
├── step02/                    # Step 2: Modular Training Framework
│   ├── train.py               # Entry with argparse
│   ├── utils.py               # Trainer class, checkpoint, TensorBoard
│   ├── train-explain.py       # Explained version
│   ├── utils-explain.py       # Explained version
│   └── step-02-模块化模型训练.md
├── step03/                    # Step 3: Vision Transformer
│   ├── model.py               # ViT architecture
│   ├── train_transformer.py   # Training script
│   ├── utils.py               # Training utilities
│   ├── model-explain.py       # Explained version
│   └── step-03-vision-transformer.md
├── step04/                    # Step 4: Image Preprocessing
│   ├── model.py
│   ├── train_transformer.py
│   ├── utils.py
│   ├── analyze.py
│   └── step-04.md
├── step05/                    # Step 5: Normalization & Advanced Optimization
│   ├── model_step5.py
│   ├── train_step5.py
│   ├── utils.py
│   ├── ablation_step5.py
│   └── step-05.md             # 26KB — detailed tutorial
├── step06/                    # Step 6: PyTorch Core Mechanisms
│   ├── main.py
│   ├── model.py
│   ├── train.py
│   ├── datamanager.py
│   ├── config.py
│   ├── step06.py
│   └── step6.md
├── step07/                    # Step 7: Distributed Training (DDP)
│   ├── config.py              # Config dataclass
│   ├── model.py               # VisionTransformer
│   ├── datamanager.py         # DistributedSampler + DDP setup
│   ├── trainer_ddp.py         # DDPTrainer (rank-0 guards, checkpoints)
│   ├── train.py               # Unified entry (DDP / single-card)
│   ├── train_ddp.py           # Early standalone DDP script
│   └── step-07-DDP.md         # Tutorial
├── step08/                    # Step 8: Large-Scale Training Engineering
│   ├── main.py
│   ├── model.py
│   ├── moe.py                 # Mixture of Experts
│   ├── train_transformer.py
│   ├── utils.py
│   └── step-08-大规模训练工程化.md
├── step09/                    # Step 9: Data Engineering
│   ├── test/
│   │   ├── download_oscar.py
│   │   └── prepare_hf_corpus.py
│   └── data/                  # HF dataset cache
├── step10/                    # Step 10: Scaling Laws experiments
│   ├── model.py               # Scalable Vision Transformer
│   ├── scaling_laws.py        # MNIST proxy experiment runner
│   ├── scaling_laws_lm.py     # Language-model scaling experiment
│   ├── fit_scaling_law.py     # Power-law fit + compute-optimal extrapolation
│   └── step-10-scaling-laws.md
├── step11/                    # Step 11: SFT + LoRA
│   ├── model.py               # Decoder-only LM + LoRA
│   ├── sft_lora.py            # Training entry
│   ├── prepare_data.py        # Rebuild instruction dataset
│   ├── seed_data/             # Seed instructions (tracked)
│   └── step-11-sft-lora.md
├── step12/                    # Step 12: Pretraining
│   ├── prepare_corpus.py      # Offline corpus: split before repeat
│   ├── tokenizer.py           # Word-level BPE (pure stdlib)
│   ├── model.py               # GPT: RMSNorm + GQA + gated SwiGLU
│   ├── train_pretrain.py      # packing + z-loss + spike rollback
│   ├── sft_from_base.py       # Instruction fine-tune from pretrained base
│   ├── hf_reference.py        # Optional HF comparison
│   ├── data_sample/           # Tracked offline corpus
│   └── step-12-pretraining.md
├── step13/                    # Step 13: Reward Model + DPO
│   ├── make_preference_data.py
│   ├── reward_model.py
│   ├── train_rm.py
│   ├── dpo_train.py
│   ├── evaluate_winrate.py
│   └── step-13-alignment-dpo.md
├── step14/                    # Step 14: PPO + GRPO
│   ├── rewards.py             # rule / length / RM rewards
│   ├── rollout.py             # sampling + completion log-prob + GAE
│   ├── value_head.py
│   ├── ppo_train.py
│   ├── grpo_train.py
│   └── step-14-ppo-grpo.md
├── step15/                    # Step 15: Quantization
│   ├── quant_utils.py         # int8 / NF4 / QuantLinear / QLoRA
│   ├── quantize_ptq.py
│   ├── quantize_qat.py
│   ├── gptq_lite.py
│   ├── qlora_nf4.py
│   ├── benchmark.py
│   └── step-15-quantization.md
├── step16/                    # Step 16: Evaluation harness
│   ├── configs/default.yaml   # paths, judge, contamination settings
│   ├── datasets.py            # PPL holdout + 50 template tasks
│   ├── metrics.py             # PPL/BPC/EM/F1/bootstrap CI
│   ├── adapters.py            # Step 11–14 live + Step 12–15 historical
│   ├── judge.py               # mock / OpenAI pointwise & pairwise
│   ├── contamination.py       # 13-gram overlap detection
│   ├── eval_harness.py        # unified entry point
│   ├── ablation_table.py      # historical results → one table
│   ├── report.py              # summary.json → report.md
│   └── step-16-evaluation.md
├── step17/                    # Step 17: Inference & serving
│   ├── kv_cache.py            # KV cache + incremental decode (equivalence vs step12)
│   ├── gqa_infer.py           # MHA/GQA/MQA cache size + decode cost
│   ├── paged_kv.py            # block table / allocator simulation
│   ├── continuous_batching.py # per-step scheduler over padded KV
│   ├── speculative.py         # distilled 2-layer draft + target verification
│   ├── server.py              # FastAPI /health, /generate, /stats
│   ├── bench.py               # concurrency → TTFT / tokens-s CSV
│   ├── export_onnx.py         # optional exercise: full-forward ONNX + ORT parity
│   ├── tensorrt_exercise.py   # optional exercise: ONNX -> TensorRT engine + GPU parity
│   ├── results/               # infer.json, bench.csv (generated)
│   └── step-17-inference.md
├── step18/                    # Step 18: Mixture of Experts
│   ├── moe.py                 # Router / Expert / aux loss / capacity / MoEStats
│   ├── model_moe.py           # MoEGPT + matched-activated-param accounting
│   ├── train_compare.py       # dense vs MoE, same data & budget
│   ├── diagnose_moe.py        # data adequacy / gap / routing entropy / expert redundancy
│   ├── build_corpus.py        # non-repeated HF or local corpus builder
│   ├── run_corpus_experiment.py  # dense vs MoE paired learning curves
│   ├── build_scaling_points.py   # nested 1.1M/2.2M/4.4M/8.8M points for the crossover fit
│   ├── fit_scaling_moe.py        # L(D)=Linf+a·D^-alpha fit + crossover solve
│   ├── results/               # moe.json, diagnose.json, corpus_hf.json, corpus_books.json
│   ├── docs/corpus-scale-experiment.md  # 2M/8.8M 语料实验的理论与结果
│   ├── docs/scaling-points.md   # 数据缩放点协议与待跑清单
│   └── step-18-moe.md
├── step19/                    # Step 19: Long context (RoPE extension)
│   ├── rope_ext.py            # raw / PI / NTK / YaRN tables + buffer rebuild
│   ├── needle.py              # content-needle + position-bucket tasks
│   ├── train_needle.py        # curriculum fine-tune inside the window
│   ├── compare_rope.py        # frozen weights, 4 RoPE variants at 512/2048/4096
│   ├── results/               # rope*.json
│   └── step-19-long-context.md
├── step20/                    # Step 20: Multimodal (tiny CLIP + captioning)
│   ├── data.py                # MNIST + template captions (BOS/EOS/PAD)
│   ├── model.py               # ImageEncoder / TextEncoder / TinyCLIP / CaptionDecoder
│   ├── train_clip.py          # symmetric InfoNCE + retrieval metrics
│   ├── train_caption.py       # frozen vision encoder + caption decoder
│   ├── results/multimodal.json
│   └── step-20-multimodal.md
├── step21/                    # Step 21: RAG engineering
│   ├── prepare_docs.py        # md/html/docx/pptx/pdf → Markdown
│   ├── tag_docs.py            # front-matter + tag rules + schema
│   ├── chunk_docs.py          # span chunking + code protection + coverage
│   ├── bm25.py                # BM25 with CJK bigrams
│   ├── embed_index.py         # hashed TF-IDF → SVD, cache, versioned index
│   ├── retriever.py           # bm25 / dense / hybrid(RRF) / MMR
│   ├── rag_pipeline.py        # numbered evidence, citations, abstention
│   ├── eval_rag.py            # recall@5 / MRR / nDCG / citation / incremental
│   ├── rerank.py              # learned feature reranker (synthetic section labels)
│   ├── eval_rerank.py         # hybrid vs heuristic vs learned (pool vs reorder-only)
│   ├── rerank_ce.py           # cross-encoder reranker (documented negative)
│   ├── probe_rerank.py        # controlled promotion probe (rank 6..20 → top-5)
│   ├── scifact_rerank.py      # public-qrels control experiment (BEIR/SciFact)
│   ├── siliconflow.py         # SiliconFlow rerank client (bge-reranker-v2-m3) + mock
│   ├── docs/siliconflow-rerank.md  # API setup, pricing, limits, runbook
│   ├── qa/qa.jsonl            # 20 answerable + 5 unanswerable
│   └── step-21-rag.md
├── step22/                    # Step 22: Agent engineering
│   ├── agent_core.py          # ReAct loop, tool registry, scripted policy
│   ├── tools.py               # safe calculator / KB search / mock weather / memory tools
│   ├── memory.py              # SQLite 3-tier memory (char budget, support, decay)
│   ├── knowledge.py           # facts with confidence, supersede chain
│   ├── memory_to_knowledge.py # support-based promotion + conflict rejection
│   ├── cot.py                 # majority vote / agreement
│   ├── policy_llm.py          # SiliconFlow chat policy with JSON retry
│   ├── agent_compose.py       # Agent-as-Tool / planner-executor
│   ├── continuous_dev.py      # version registry + eval gate + rollback
│   ├── companion.py           # profile + proactive suggestion + consent gate
│   ├── agent_eval.py          # scripted suite, memory ablation, LLM run
│   └── step-22-agent.md
├── step23/                    # Step 23: Capstone pipeline
│   ├── pipeline.py            # stage orchestration + state/resume + dry-run
│   ├── quant_gpt.py           # int8 PTQ for the Step 12 GPT (reuses step15 utils)
│   ├── capstone_report.py     # results/*.json → report.md (missing-tolerant)
│   ├── configs/               # tiny (CPU) / cloud_smoke (10 min GPU) / cloud (full)
│   ├── notebook_setup.sh      # Notebook/单卡：设备检查 → 数据 → dry-run → smoke/full
│   ├── collect_results.py     # results/ → 摘要 + handoff zip
│   ├── token_check.py         # ModelScope / AI Studio token 只读校验
│   ├── run_and_record.sh      # GPU 跑一次：tee 日志 + manifest + handoff
│   ├── run_manifest.py        # 平台/设备/版本/git/config hash 记录
│   ├── expectations.py        # 吞吐/耗时/量化/延迟的预期窗口与判定
│   ├── history.py             # 实测值序列（与预期窗口分开）
│   ├── kaggle/                # 无交互驱动：push.sh + kernel.py + metadata
│   └── step-23-capstone.md
├── step24/                    # Step 24: knowledge distillation (index only)
├── step25/                    # Step 25: tool contracts
│   ├── tool_schema.py         # JSON Schema contracts + validation
│   ├── tool_runtime.py        # closed error taxonomy, one retry, idempotency
│   ├── eval_tools.py          # 50 tasks (E3) + control run
│   └── README.md
├── step26/                    # Step 26: long-term memory
│   ├── memory_store.py        # scopes, dedup, conflict, TTL, log + index
│   ├── embed.py               # offline hashing embedder (lexical)
│   ├── vector_index.py        # vector index + RRF
│   ├── eval_retrieval.py      # RQ-02 lexical vs vector vs hybrid
│   ├── eval_multiscope.py     # E5 multi-scope memory (30 questions)
│   └── README.md
├── step27/                    # Step 27: knowledge objects
│   ├── registry.py            # semver, resolve, execute, verifier
│   ├── online_update.py       # #23 online update: gate, events, rollback
│   ├── eval_online.py         # #23 fixed 3-round experiment
│   ├── objects/               # two versions of one object
│   └── README.md
├── step28/                    # Step 28: multi-agent routing
│   ├── agent_card.py          # capability card + validation
│   ├── protocol.py            # task state machine, cooperative cancel
│   ├── budget.py              # calls / tokens / wall clock
│   ├── router.py              # small -> planner escalation (once)
│   ├── serve.py               # A2A subset peer (FastAPI)
│   ├── eval_multi.py          # 40 tasks: single vs routed
│   └── README.md
├── step29/                    # Step 29: capstone II
│   ├── capstone2_pipeline.py  # prepare → train → eval → report (resume)
│   ├── task_set.py            # 40 tasks: 10 memory / 10 skill / 20 both
│   ├── arms.py                # four arms, nothing else
│   ├── skill_gate.py          # two candidates + verifier gate
│   ├── eval_suite.py          # bootstrap CIs + rollback
│   ├── capstone2_report.py    # four acceptance criteria
│   ├── distill.py             # E2 distillation vs CE-only (fixed KL/shift)
│   ├── e2_retest_v2.py        # E2 v2: tri-split, teacher gate, 3-seed test
│   ├── e2_kaggle_kernel_v2.py # E2 v2 Kaggle T4 kernel
│   ├── e2_kaggle_kernel.py    # E2 v1 retest GPU kernel
│   ├── domain_corpus.py       # #21 IMDb clean/dedupe/3-way split
│   ├── domain_distill.py      # #21 H1/H2 domain KD vs domain/general CE
│   ├── domain_distill_kernel.py # #21 Kaggle T4 kernel
│   ├── domain_replay.py       # #21b 80/20 replay + verifiable blocks/verdicts
│   ├── domain_replay_kernel.py # #21b Kaggle T4 kernel
│   ├── domain_replay10.py     # #21c 10% replay variant
│   ├── domain_replay10_kernel.py # #21c Kaggle T4 kernel
│   ├── domain_replay_late.py  # #21d late-replay curriculum variant
│   ├── domain_replay_late_kernel.py # #21d Kaggle T4 kernel
│   ├── verify_replay.py       # #21b–d raw-block recomputation verifier
│   ├── domain_adapt22.py      # #22 frozen base + LoRA (frozen protocol)
│   ├── domain_adapt22_kernel.py # #22 Kaggle T4 entry (P1→P2→P3→P4; run v2 partial)
│   ├── verify_domain_adaptation22.py # #22 package verifier
│   ├── kaggle_kernel.py       # GPU run entry
│   └── README.md
├── experiments/               # cross-step experiments
│   ├── backfill/              # GPU backfill suite (Kaggle)
│   └── memstore_bench.py      # storage benchmark (files vs index vs log)
├── mathviz/plots.py           # math figures for docs/figures
└── action/                    # Practical project: Motion Detection
    ├── motion_detector.py     # Main detector (312 lines, most complete)
    ├── auto_label_monitor.py  # Auto-labeling via file watch
    ├── transform.py           # Dataset split utilities
    ├── train.py               # YOLO training entry
    ├── test_camera.py         # Camera connectivity test
    ├── data.yaml              # YOLO dataset config
    └── checkpoints/           # Trained models
```

---

## What We Want / What We Don't

### What we want

- **Fix real bugs, well.** Reproduce the symptom on current main, fix the whole bug class (sibling call paths included).
- **Keep steps self-contained.** Each step directory should be runnable independently (`cd stepXX && python train.py`).
- **Explain vs. code separation.** Keep `_explain.py` files as documentation-only supplements. The main `.py` files should be clean and runnable.
- **Chinese tutorial docs.** `.md` files are primarily in Chinese for the target audience. Keep them aligned with the code.
- **Progressive complexity.** Each step introduces exactly one new major concept. Don't skip ahead.

### What we don't want

- **Orphan documentation.** Every `.md` tutorial must reference actual code in its step directory. If the code changes, the doc must change too.
- **Hardcoded paths.** Use relative paths or `Path(__file__).parent` instead of `/mnt/vm2/...` or `/home/wayne/...`.
- **Mixed Python versions.** The project uses Python 3.12 (in `.env/`). Don't introduce 3.10 or 3.8 specific syntax.
- **Committing `.env/` or model checkpoints.** They're gitignored, but verify before adding new files.
- **Changing the learning progression.** The 9-step core structure is intentional. New material should fit within or extend it (Steps 10–22 form the LLM track), not restructure it.

---

## Running Each Step

### Prerequisites

- Python 3.12
- Virtual environment in `.env/` (contains torch, torchvision, ultralytics, opencv-python, etc.)
- CUDA GPU：**训练/调优使用云端 GPU（最低 8GB 显存）**；本地 CPU 仅用于数据准备、smoke 与推理

### Quick start

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor

# Activate virtual environment
source .env/bin/activate

# Run any step independently
cd step01 && python step1_mnist.py          # MLP on MNIST
cd step02 && python train.py --epochs 10    # Modular training
cd step03 && python train_transformer.py    # ViT on MNIST
cd step10 && python scaling_laws.py --config minimal --epochs 3   # Scaling laws
cd step11 && python prepare_data.py --expand 330                   # Build SFT data
cd step11 && python sft_lora.py --epochs 20                        # SFT + LoRA
cd step12 && python prepare_corpus.py --chars 200000               # Build pretrain corpus
cd step12 && python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json
cd step12 && python train_pretrain.py --preset tiny --max-steps 200 --device cpu
cd action && python motion_detector.py      # Motion detection
```

### Tests

```bash
.env/bin/python -m pytest -q          # full suite
.env/bin/python -m pytest tests/test_step11_sft.py -q
```

### README 冒烟（make smoke）

README 里的 CPU smoke 命令由脚本自动解析并逐条执行，**不要手工维护第二份命令清单**：

```bash
make smoke                        # 全部章节（约 19 分钟）
ONLY=step25 make smoke            # 只跑一章
TIMEOUT=1800 make smoke           # 单条超时
```

- 最近一次全量：2026-12-22，24/24 通过（约 25 分钟）；
- 失败日志在 `smoke_logs/`；
- 同时有 `scripts/check_readme.py` 校验 README 的章节数/图数/链接。

### TensorBoard

All steps that use TensorBoard log to `runs/` or `logs/` subdirectories:

```bash
tensorboard --logdir=runs   # for steps 1-8
tensorboard --logdir=logs   # for step 2
```

---

## Code Conventions

### File naming

- Main code: `snake_case.py` (Step 08 renamed `train_amp.py` / `train_fsdp.py` / `train_deepspeed.py`)
- Explained versions: historical suffix `.py-explain.py` (e.g. `mlp_tutorial.py-explain.py`) is grandfathered; keep as supplementary, don't require
- Tutorial docs: kebab-case with Chinese, `.md` (historical names grandfathered; no mass rename)
- No hyphens in Python module filenames

### Python style

- No trailing whitespace
- 4-space indentation (standard)
- `if __name__ == "__main__":` guard on all runnable scripts
- Use `Path` from pathlib for file paths

### Model saving

- Checkpoint name: `latest.pt` (always overwritten)
- Best model: `best.pt` (only updated when accuracy improves)
- Format: `{'epoch': int, 'model': state_dict, 'optimizer': state_dict}`

### Comment style

- Chinese comments are expected in tutorial context
- Use `'''` blocks for concept explanations, not inline `#` comments
- `_explain.py` files are documentation — they don't need to be runnable, they need to be educational

---

## Completeness Checklist

For each step, verify:

- [ ] Main `.py` file is runnable (no import errors, no hardcoded paths)
- [ ] Tutorial `.md` file covers: objective, concepts, code walkthrough, expected output
- [ ] `_explain.py` files (if they exist) are aligned with the main code
- [ ] Checkpoints directory exists or is created on first run
- [ ] No references to absolute paths outside the project

---

## Progress Status

| Step | Code | Docs | Dataset | Notes |
|------|------|------|---------|-------|
| 01 | 4 .py files (2 explain) | step-01-mlp.md | MNIST (downloaded) | MLP + MNIST; tutorial aligned with `mlp_tutorial.py`. |
| 02 | 4 .py files (2 explain) | step-02-模块化模型训练.md | MNIST (downloaded) | `Trainer` with auto-resume `latest.pt` + TensorBoard (`logs/`); tutorial rewritten to match code. |
| 03 | 5 .py files | step-03-vision-transformer.md | MNIST (downloaded) | ViT implementation present. Checkpoint best.pt exists (~156MB). |
| 04 | 6 .py files | step-04.md, README.md | MNIST (downloaded) | Augmentation analysis, better transforms. |
| 05 | 7 .py files | step-05.md (26KB!) | MNIST (downloaded) | Most detailed step. Normalization, RoPE, FlashAttention topics. |
| 06 | 8 .py files | step6.md, step-06-精简教学版...md | MNIST (downloaded) | Deep dive into autograd, gradients, optimizer internals. |
| 07 | 7 .py files + README | step-07-DDP.md | MNIST (downloaded) | Unified `train.py` + `DDPTrainer`; T4×2 NCCL verified (Test Acc 95.1%); evidence `step23/results/ddp_t4x2/`. |
| 08 | 5 .py files | step-08-大规模训练工程化.md | MNIST (downloaded) | MoE, AMP, FSDP. best_model.pth exists (~724MB). |
| 09 | 3 .py files | step-09-数据工程.md | HF cache | Data engineering. Tokenizer / dedup / mixture / preprocess. |
| 10 | 5 .py files | step-10-scaling-laws.md | MNIST (downloaded) | MNIST proxy (9 configs) + language-model scaling + power-law fit. CPU-only works. |
| 11 | 6 .py files | step-11-sft-lora.md | Instruction JSONL (389 samples, generated) | Decoder-only LM + LoRA SFT. Run `prepare_data.py` first. ~4.3M params, 0.57% trainable. |
| 12 | 7 .py files | step-12-pretraining.md | Offline sample + generated corpus | GPT pretraining: RMSNorm/GQA/SwiGLU, packing, z-loss, spike rollback. tiny 3.1M, CPU 200 steps ~90s; then SFT from base. |
| 13 | 5 .py files | step-13-alignment-dpo.md | Preferences (389 pairs, generated) | Bradley-Terry RM + DPO. RM acc 0.881; DPO margin +0.29 @120 steps. |
| 14 | 6 .py files | step-14-ppo-grpo.md | Preferences (reused) | PPO (GAE/clip/KL) + GRPO (group-relative). Reward flat at this model scale; mechanics verified by tests. |
| 15 | 7 .py files | step-15-quantization.md | Reuses step11 data | PTQ int8 (3.9x, +0.03 PPL), GPTQ-lite (+0.004), QAT, NF4 QLoRA (7x, 0.69% trainable). |
| 16 | 9 .py + configs | step-16-evaluation.md, README.md | PPL holdout + 50 tasks | Unified harness: completion-only PPL, BPC, bootstrap CI, mock/OpenAI judge, 13-gram contamination. 59 tests. |
| 17 | 9 .py files | step-17-inference.md, README.md | Step 12 `sft.pt` | KV cache 2.4e-06 equiv, 4.1x @64 / 9.3x @256 (`ctx320` measurement-only ckpt); GQA 1:0.25:0.125; paged KV 25% saved; continuous batching 1.32x (100% vs 62.5% slots); speculative 1.11x (rollout-distilled draft); FastAPI + bench; optional ONNX/TensorRT exercises verified (TensorRT 10.16.1.11/cu12 tiny GPT fp16 max|Δlogits| 1.9e-6, GPU 0.136ms). 31 tests. |
| 18 | 7 .py files | step-18-moe.md, README.md, docs/corpus-scale-experiment.md, docs/scaling-points.md | Step 12 corpus + wikitext-103 + local books | 4 experts / top-2, matched activated FFN. Paired curves: MoE better by 0.014 (HF) / 0.035 (books) nats. Scaling sweep 1.1–8.8M tokens: crossover ≈1.98M tokens (4.6 t/p), empirical 2–4.5M; MoE worse at 5 t/p. Fixed an aux-in-eval bug worth 0.06 nats. 38 tests. |
| 19 | 4 .py files | step-19-long-context.md, README.md | Step 12 `best.pt` + synthetic needle | PI/NTK/YaRN + needle tasks. 2k (+8–9.4pp) and 4k (+26–36pp) training-free; PI costs up to −25pp in-window; 15pp gate met at 8× not 4×. 16 tests. |
| 20 | 4 .py files | step-20-multimodal.md, README.md | MNIST + template captions | Tiny CLIP: digit acc 0.960 (chance 0.10), caption R@1 0.321 (chance 0.033, ceiling ~1/3); frozen-vision caption: loss 2.04→0.005, exact-match 0.950. 11 tests. |
| 21 | 12 .py files | step-21-rag.md, README.md, qa/qa.jsonl, docs/siliconflow-rerank.md | 39 repo docs + 5 format fixtures + SciFact | 5 formats, 625 chunks, coverage 0; recall@5 1.00; **rerank proven only with a pretrained model**: local +0.3pp, API bge-reranker-v2-m3 +4.33pp recall@5 (CI [1.0, 8.0]) and +6.41pp MRR; citation 1.0; abstention 0.8. |
| 22 | 11 .py files | step-22-agent.md, README.md | SiliconFlow chat + local SQLite | ReAct loop + 5 tools; 3-tier memory with char budget / usage_hint / support counting / decay; knowledge promotion with supersede margin and conflict rejection; CoT self-consistency; Agent-as-Tool; version gate; companion consent gate. Scripted 4/4, Qwen3-8B 2/2. 20 tests. |
| 23 | 7 .py files + configs | step-23-capstone.md, README.md | step12 corpus + step11 SFT data | Pipeline: prepare→pretrain→sft→quant→eval→serve→extension(report). CPU tiny ~35s: val 5.30→4.80, int8 PPL Δ−0.02 @3.94x, serve p50 22ms, RoPE PPL 128/256/512. Resume skips completed stages; found step15↔step12 checkpoint incompatibility. run_and_record.sh records per-stage logs, CPU/wall time, nvidia-smi samples and a manifest (incl. checkpoint sha256); report has 运行证据 + 实测 vs 预期 (hard gate = 5x CPU baseline) + 同档位历史. Headless Kaggle driver (step23/kaggle): zip dataset + proxychains for blob PUT. T4 cloud_smoke: 53,726 tok/s, 105s, int8 Δ−0.08 @3.94x, p95 181ms, evidence in results/t4_smoke. 29 tests. |
| 24 | 1 file | README only | none | Distillation index; merged into Step 29 plan. |
| 25 | 4 .py files | README.md | local KB | Tool contracts: JSON Schema, closed error taxonomy (5 codes), one retry, idempotency; 50 tasks (E3): completion 1.00 (CI 0.929–1.00) vs 0.72 (CI 0.583–0.825) without schema; internal 0 vs 9. 11 tests. |
| 26 | 7 .py files | README.md | synthetic corpus | Four scopes, dedup, supersede margin 0.1, TTL archive, append-only log + rebuildable SQLite/vector index. RQ-02 inconclusive; RQ-02b confirmed (1.00 vs 0.688). E5: scoped 0.867 vs unscoped 0.467 vs flat 0.067 (CI exclude 0), conflict 2/2. 19 tests. |
| 27 | 5 .py + objects | README.md | JSON objects | Knowledge objects as versioned callable units: signature, semver pinning, trace, verifier, failure containment. #23 online update: feedback→bounded synthesis→CI+zero-regression gate→promote/reject→idempotent rollback; event-log replay; Round1 promote v1.1.0 (Δ+1.0 CI [1,1]), Round2 v1.2.0 reject regression, rollback v1.0.0 → confirmed. 13 tests. |
| 28 | 6 .py files | README.md | local KB | Two-level routing: small executor handles 75% of tasks, `unavailable` escalates once; hard errors never retry; cooperative cancel; A2A-subset peer. 40 tasks: completion 1.00 = 1.00, cost 3.00 → 1.75 (CI excludes 0), escalation 0.25. 8 tests. |
| 29 | 24 .py files + configs | README.md | synthetic tasks + step27 objects + IMDb/WikiText | Four arms x 40 tasks: baseline 0.00, memory 0.25, skills 0.75, both 0.975 (CI [0.925, 1.0]); calls 1.75 → 1.52; one skill accepted / one rejected; rollback to 0.00. E2 v1 negative; E2 v2 confirmed (gate ΔCE −0.3345; test ΔCE −0.0588 CI [−0.0601,−0.0573]); #21 domain distillation confirmed (H1 −0.0681; H2 −0.4634; general regression +0.4013); #21b replay 20% partial (gap 62.8%, retention 36.4%); #21c replay 10% not_confirmed (gap 42.2%, retention 74.3%); #21d late replay partial (gap 58.8%, retention 72.9%); replay line closed; #22 protocol FROZEN + Gate 3/4 complete (T4 kernel v2, commit 703e048): verdict partial — Benefit 58.3% passed (general adapter_on−domain_kd ΔCE −0.2340 CI [−0.2451,−0.2224]), Retention failed (domain adapter_on−domain_base ΔCE +0.3266 CI [0.3218,0.3314], ratio −4.80), Interference_general +0.1673 positive; P2 r2/r8 diagnostics only; full verifiable package + P4 verify ok; no extra seeds/tuning. 46 tests. |
| action | 6 files | (no dedicated doc) | None (live camera) | Most polished practical project. Motion detection + auto-labeling. |
