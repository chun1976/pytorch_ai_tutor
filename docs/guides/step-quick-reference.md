# 章节快速参考（Step 01–29）

> 28 个可运行章节 + `step24` 索引；命令从仓库根目录执行，默认 CPU smoke，正式训练按 `docs/guides/cloud-gpu-guide.md` 换 `--device cuda`。
> `make smoke` 直接解析并执行 `README.md` 的运行示例，本页是速查索引。

| Step | 核心概念 | 最小运行命令 | 主要产物 / 验收 |
|---|---|---|---|
| 01 | MLP、CrossEntropy、Adam | `(cd step01 && python mlp_tutorial.py --epochs 15 --lr 1e-3)` | `checkpoints/best_mlp.pth`；测试准确率 >97% |
| 02 | Trainer、checkpoint、TensorBoard | `(cd step02 && python train.py --batch-size 128 --epochs 10 --lr 0.001)` | `checkpoints/latest.pt` / `best.pt`；`logs/` |
| 03 | Patch Embedding、Transformer Encoder | `(cd step03 && python train_transformer.py --epochs 1)` | `checkpoints/latest.pt`、`best.pt` |
| 04 | transforms、增强 pipeline、MNIST/CIFAR 对比 | `(cd step04 && python transform_demo.py && python data_augmentation.py --epochs 1)` | `checkpoints/best_aug.pth`；`analyze_cifar10.py` 做 CIFAR 基准 |
| 05 | LayerNorm、RoPE、FlashAttention 回退 | `(cd step05 && python train_step5.py --epochs 5)`；加 `--rope` 开关 | `checkpoints/latest.pt` / `best.pt`；`logs/` |
| 06 | Autograd、hook、学习率调度器、OOP 框架 | `(cd step06 && python main.py --epochs 5)`；`core_mechanics.py` 单独演示 | `checkpoints/`；`runs/` |
| 07 | DDP、DistributedSampler、rank-0 守卫 | `(cd step07 && torchrun --standalone --nproc_per_node=2 train_ddp.py --epochs 1)` | `checkpoints/latest_ddp.pth`；T4×2 证据 `step23/results/ddp_t4x2/` |
| 08 | AMP、FSDP、DeepSpeed ZeRO | `(cd step08 && python train_amp.py --epochs 5)`；FSDP/DeepSpeed 需多卡与额外依赖 | `checkpoints/`；`benchmark_comparison.py` |
| 09 | 数据工程：tokenizer、去重、混合、预处理 | `(cd step09 && python tokenizer_train.py --vocab-size 5000)` | 生成的 tokenizer / 数据文件 |
| 10 | Scaling Laws、幂律拟合、compute-optimal | `(cd step10 && python scaling_laws.py --config minimal --epochs 3 --device cpu)` | `results/scaling_laws.json`、拟合结果 |
| 11 | SFT + LoRA、数据扩充、LoRA 导出/评估 | `(cd step11 && python prepare_data.py --expand 330 && python sft_lora.py --epochs 1 --batch-size 4 --lora-rank 4)` | `checkpoints/`、SFT 数据 |
| 12 | 预训练 GPT：RMSNorm/GQA/SwiGLU、packing、z-loss | `(cd step12 && python prepare_corpus.py --chars 200000 && python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json && python train_pretrain.py --preset tiny --max-steps 200 --device cpu && python sft_from_base.py --max-steps 100 --device cpu)` | `checkpoints/latest.pt`、`sft.pt` |
| 13 | 奖励模型（Bradley-Terry）+ DPO | `(cd step13 && python make_preference_data.py && python train_rm.py --epochs 1 --device cpu && python dpo_train.py --max-steps 40 --device cpu)` | `results/rm.json`、`results/dpo.json` |
| 14 | PPO（GAE/clip/KL）与 GRPO | `(cd step14 && python ppo_train.py --steps 10 --device cpu && python grpo_train.py --steps 10 --device cpu)` | `results/ppo.json`、`results/grpo.json` |
| 15 | int8 PTQ、QAT、GPTQ-lite、NF4 QLoRA | `(cd step15 && python benchmark.py --device cpu && python qlora_nf4.py --steps 20 --device cpu)` | `results/benchmark.json`、`qlora.json` |
| 16 | 统一评估：PPL/BPC、EM/F1、judge、污染检测 | `(cd step16 && python eval_harness.py --config configs/default.yaml)` | `results/summary.json`、报告 |
| 17 | KV cache、GQA、paged KV、连续批处理、FastAPI | `(cd step17 && python kv_cache.py --seq-lens 64 96 && python bench.py --concurrency 1 2 4)` | `results/infer.json`、`bench.csv` |
| 18 | MoE 路由、负载均衡、dense 对照、缩放实验 | `(cd step18 && python train_compare.py --steps 40 --eval-batches 2)` | `results/moe.json`、诊断结果 |
| 19 | RoPE 扩展：PI / NTK / YaRN、needle 任务 | `(cd step19 && python compare_rope.py --checkpoint ../step12/checkpoints/latest.pt --target-len 1024 --n-per-depth 5)` | `results/rope.json` |
| 20 | tiny CLIP、InfoNCE、冻结视觉 caption | `(cd step20 && python train_clip.py --steps 100 && python train_caption.py --steps 50)` | `results/multimodal.json` |
| 21 | RAG：文档转换、切分、BM25/向量/RRF、引用、拒答、重排 | `(cd step21 && python prepare_docs.py --input ../docs ../step17 --out data/docs_md)`；评测见 `eval_rag.py` / `eval_rerank.py` | `step21/qa/qa.jsonl` 评测报告与 `results/` |
| 22 | ReAct、工具、三层记忆、记忆→知识、CoT、版本门禁 | `(cd step22 && python agent_eval.py)` | `results/agent_eval.json` |
| 23 | Capstone I：prepare→pretrain→sft→quant→eval→serve→extension | `(cd step23 && python pipeline.py)`（需先有 `step12/data/tokenizer.json` 与 `step11/data/alpaca_style.jsonl`） | `step23/results/report.md` |
| 24 | 知识蒸馏（可选索引） | 无独立脚本；实现并入 `step29/distill.py` | 见 `step24/README.md`、`docs/research/E2-retest-2.md` |
| 25 | 工具契约：JSON Schema、错误分类、重试、幂等 | `(cd step25 && python eval_tools.py && python eval_tools.py --no-validate --out results/tools_no_schema.json)` | `results/tools.json`、`tools_no_schema.json`；50 题 |
| 26 | 长期记忆：作用域、去重/冲突/TTL、向量+RRF | `(cd step26 && python eval_retrieval.py && python eval_multiscope.py)` | `results/retrieval.json`、`e5_multiscope.json` |
| 27 | 知识对象：签名、semver、调用链、verifier；#23 在线更新门禁/回滚 | `(cd step27 && python -c "from registry import Registry; print(Registry('objects').resolve('add_2_3').version)" && python eval_online.py)` | 解析版本号；`results/online.json`（反馈→门禁→promote/reject/rollback） |
| 28 | 多 Agent：两級路由、预算、协作取消、A2A 子集 | `(cd step28 && python eval_multi.py)` | `results/multi_agent.json`、trace |
| 29 | Capstone II：四臂 × 40 题、门禁、回滚、E2 蒸馏、#21 领域蒸馏、#21b Replay | `(cd step29 && python capstone2_pipeline.py --config configs/tiny.yaml --skip-train)` | `results/metrics.json`、`report.md`；E2 v2 `e2_retest_v2.json`；#21 `domain_distill.json`；#21b `domain_replay.json`+`domain_replay_blocks.npz`；#21c `domain_replay_10.json`+`domain_replay_10_blocks.npz`；#21d `domain_replay_late.json`+`domain_replay_late_blocks.npz`（`verify_replay.py` 可复算） |

## 约定

- 详细讲解看各 `stepXX/README.md` 与教程 `.md`；训练/调优在云端 GPU（见 `docs/guides/cloud-gpu-guide.md`）。
- 结果文件（`step*/results/`）是量化结论的唯一来源；文档中的数字应与结果 JSON/CSV 对应。
