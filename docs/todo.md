# torch-ai-tutor 待办计划

## Phase 1：已完成 ✅

- [x] Step 01-09 代码修复与统一
- [x] 冗余文件清理
- [x] 数据工程脚本创建（tokenizer/dedup/mixture/preprocess）
- [x] DDP 分布式训练实现（Step 07）
- [x] PyTorch 核心机制补充（Step 06）

## Phase 2：已完成 ✅

- [x] Step 01 MLP 教程合并（mlp_tutorial.py）
- [x] Step 05 文档合并（4→1）
- [x] action/transformer.py 重命名为 dataset_split.py
- [x] README.md 更新对齐实际结构

## Phase 3：进行中

### Step 08：大规模训练工程化 ✅

- [x] 创建 `train-amp.py`（AMP 混合精度训练）
- [x] 创建 `train-deepspeed.py`（DeepSpeed ZeRO 集成）
- [x] 创建 `train-fsdp.py`（FSDP 原生分片）
- [x] 创建 `step-08-大规模训练工程化.md` 教程文档
- [x] 统一 LargeViT 模型（从 model.py import，修复 d_model 不一致）
- [x] 修复版本兼容：`torch.amp.GradScaler` → `torch.cuda.amp.GradScaler()`（兼容 PyTorch 1.6~2.x）
- [x] 修复版本兼容：AMP/CPU 回退 — CPU 环境下自动禁用 autocast+GradScaler
- [ ] 验证：在有限显存下训练更大模型不 OOM（需要 CUDA 环境）
- [ ] 验证：`torchrun` 可执行 FSDP 多进程训练（需要 CUDA 环境）

### Step 10+：大模型训练进阶

- [ ] Step 10：Scaling Laws 实验（Chinchilla 曲线复现）
- [ ] Step 11：监督微调 SFT + LoRA/QLoRA
- [ ] Step 12：偏好对齐（Reward Model + DPO）
- [ ] Step 13：MoE 架构实现
- [ ] Step 14：多模态预训练（CLIP/LLaVA 基础）
- [ ] Step 15：持续预训练 + 领域自适应
- [ ] Step 16：可靠实验复现 + ablation 规范
- [ ] Step 17：知识蒸馏（Teacher-Student）
- [ ] Step 18：模型量化（PTQ/QAT/AWQ/GPTQ）
- [ ] Step 19：推理引擎与服务化部署（vLLM/TGI）
- [ ] Step 20：模型评估与 A/B 测试

### 质量保障

- [ ] 每个 step 的 Python 文件通过 `py_compile` 验证
- [ ] Step 01-04 确保能跑通 1 epoch
- [ ] Step 07 DDP 确保 `torchrun` 可执行
- [ ] 所有 `.md` 教程检查链接与引用
- [ ] 统一命名规范（kebab-case）

### 文档完善

- [ ] 为每个 step 添加快速参考卡片（1 页）
- [ ] 完善 `ai_grow_path.md` 的工程化项目推荐
- [ ] 添加常见问题 FAQ
- [ ] 创建 Docker 开发环境配置
