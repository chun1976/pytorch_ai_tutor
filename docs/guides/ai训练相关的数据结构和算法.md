# AI 训练相关的数据结构、算法与技术栈

> 本文档基于 [ai_grow_path.md](../plans/ai_grow_path.md) 的完整成长路径结构编写，覆盖从初级 AI 工程师 → 中级 → 高级 → AI 科学家的全部关键技术栈。每个阶段对应 torch-ai-tutor 项目的实际代码目录，可直接对照学习。

---

## 📊 总览：AI 全知识体系概念图

```
AI 技能体系概念图
├── 1. 工程基础
│   ├── Python（语言特性、异步、类型系统）
│   ├── PyTorch（Tensor、Autograd、Module）
│   ├── GPU 基础（CUDA、显存、算子）
│   └── 部署（FastAPI、Docker、ONNX/TensorRT）
│
├── 2. 数学地基
│   ├── 线性代数（矩阵、SVD）
│   ├── 概率论（分布、KL、熵）
│   ├── 微积分（链式、梯度）
│   └── 优化基础（SGD、Adam、正则化）
│
├── 3. 机器学习基础
│   ├── 回归&分类（LR、SVM）
│   ├── 树模型（XGBoost）
│   └── 评估指标（AUC、F1、Loss 行为）
│
├── 4. 深度学习核心体系
│   ├── CNN & RNN 家族
│   ├── Transformer
│   │   ├── Attention 机制
│   │   ├── 位置编码
│   │   ├── LayerNorm & Activation
│   │   └── 多头与残差结构
│   ├── Loss（CE、MSE、对比学习）
│   └── 优化技巧（schedule、warmup）
│
├── 5. 大模型训练技术栈
│   ├── 分布式训练（DDP、FSDP、ZeRO）
│   ├── 数据构建（清洗、混合策略）
│   ├── Tokenizer（BPE、SentencePiece）
│   ├── 预训练（self-supervised）
│   ├── 微调（SFT）
│   ├── RLHF（RM、PPO、DPO）
│   └── 推理优化（KV Cache、量化、并行）
│
├── 6. 扩展模型族
│   ├── MoE（专家稀疏）
│   ├── Diffusion（UNet、噪声调度）
│   ├── Vision models（ViT、SAM）
│   ├── 多模态（CLIP、LLava、Video）
│   └── 世界模型（latent dynamics）
│
└── 7. 达到科学家阶段的能力
    ├── 理论（能量景观、分布对齐）
    ├── 模型设计（结构创新）
    ├── 实验哲学（可复现、大规模实验）
    └── 系统工程（大规模集群训练）
```

---

## 第一阶段：初级 AI 工程师 → 中级（对应 Step 01 ~ Step 09）

### 1.1 核心数据结构：Tensor（张量）

张量是 PyTorch 中存储和变换数据的**基本单位**，支持 GPU 加速和自动求导。

**核心属性：**
| 属性 | 说明 | 示例 |
|------|------|------|
| `dtype` | 数据类型 | `torch.float32`, `torch.int64` |
| `shape` | 维度 | `(3, 224, 224)` 代表 3 通道 224×224 图像 |
| `device` | 所在设备 | `cpu` 或 `cuda:0` |
| `grad` | 梯度存储 | 同形状的张量，由 autograd 填充 |
| `grad_fn` | 计算图引用 | 指向创建该张量的函数 |

**与 NumPy 互操作：**
```python
np_arr = np.random.randn(3, 4)
tensor = torch.from_numpy(np_arr)  # 共享内存
back = tensor.numpy()              # 仍共享内存
```

**关键操作：** `view()`, `reshape()`, `permute()`, `transpose()`, `squeeze()`, `unsqueeze()`, `to(device)`

对应代码：`step01/step1_mnist.py`, `step02/utils.py`

---

### 1.2 训练算法与机制

#### 1.2.1 自动微分（Autograd）

PyTorch 的灵魂。张量在进行计算时自动构建**动态计算图**。调用 `.backward()` 后，系统依据链式法则自动计算所有参与运算参数的梯度。

```python
x = torch.tensor([2.], requires_grad=True)
y = x ** 2 + 3 * x
y.backward()
print(x.grad)  # tensor([7.]) 即 dy/dx = 2*x + 3 在 x=2 处的值
```

**核心机制：**
- **动态计算图**：每次前向传播重新构建，灵活但无法复用
- **控制梯度计算**：`torch.no_grad()` 用于推理加速；`torch.set_grad_enabled(False)` 全局禁用
- **梯度累积**：多批次累积梯度后再更新（大 batch 场景）
- **Hook 机制**：`register_forward_hook()`, `register_backward_hook()` 用于调试和监控

对应代码：`step06/step06.py`, `step06/main.py`

#### 1.2.2 神经网络模块（torch.nn）

构建模型的"乐高积木"，所有组件继承自 `nn.Module`。

**nn.Module 核心机制：**
| 方法 | 作用 |
|------|------|
| `__init__()` | 定义网络层 |
| `forward()` | 前向传播逻辑（通过 `module(x)` 调用） |
| `parameters()` | 返回所有可学习参数的迭代器 |
| `state_dict()` | 返回模型参数状态字典 |

**常用层：**
| 层类型 | 类名 | 用途 |
|--------|------|------|
| 全连接层 | `nn.Linear(in, out)` | MLP、分类头 |
| 卷积层 | `nn.Conv2d(in_ch, out_ch, kernel)` | CNN |
| 批归一化 | `nn.BatchNorm2d(num_features)` | 加速收敛 |
| Dropout | `nn.Dropout(p)` | 防止过拟合 |
| 嵌入层 | `nn.Embedding(num_embeddings, dim)` | 词向量 |
| 层归一化 | `nn.LayerNorm(normalized_shape)` | Transformer |
| 激活函数 | `nn.ReLU`, `nn.SiLU`, `nn.GELU` | 引入非线性 |

**损失函数：**
| 损失类型 | 类名 | 适用场景 |
|----------|------|----------|
| 交叉熵 | `nn.CrossEntropyLoss()` | 分类 |
| 均方误差 | `nn.MSELoss()` | 回归 |
| 对比学习 | InfoNCE（手写） | 表征学习 |

对应代码：`step01/step1_mnist.py` (MLP), `step03/model.py` (ViT), `step05/model_step5.py` (RoPE)

#### 1.2.3 优化器（torch.optim）

利用梯度更新模型参数以最小化损失。

**标准训练循环：**
```python
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

for epoch in range(num_epochs):
    for batch_data, batch_labels in dataloader:
        optimizer.zero_grad()    # 清空上一轮梯度
        loss = criterion(model(batch_data), batch_labels)
        loss.backward()          # 计算梯度
        optimizer.step()         # 更新参数
        scheduler.step()         # 调整学习率
```

**常用优化器：**
| 优化器 | 特点 | 适用场景 |
|--------|------|----------|
| `SGD` | 随机梯度下降，可带动量 | 传统 CNN 训练 |
| `Adam` | 自适应学习率，最常用 | 大多数场景 |
| `AdamW` | Adam + 权重解耦正则化 | Transformer / 大模型 |
| `RMSprop` | 自适应学习率 | RNN / 生成模型 |

**学习率调度：**
| 调度器 | 策略 |
|--------|------|
| `StepLR` | 每 N 步乘以 gamma |
| `CosineAnnealingLR` | 余弦退火 |
| `WarmupLR` | 预热后线性/余弦衰减 |

对应代码：`step02/utils.py` (Trainer + 调度器), `step06/step06.py` (优化器对比实验)

---

### 1.3 数据管道

#### 1.3.1 torch.utils.data

**Dataset 抽象类：**
```python
class MyDataset(torch.utils.data.Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
```

**DataLoader 核心功能：**
| 参数 | 作用 |
|------|------|
| `batch_size` | 批量大小 |
| `shuffle=True` | 每个 epoch 打乱数据 |
| `num_workers>0` | 多进程并行加载 |
| `pin_memory=True` | 内存锁页，加速 GPU 传输 |

#### 1.3.2 torchvision.transforms

图像预处理管道：
- **几何变换**：`RandomCrop`, `RandomHorizontalFlip`, `Resize`
- **像素变换**：`ToTensor`, `Normalize`, `ColorJitter`
- **高级增强**：`RandomErasing`, `MixUp`, `CutMix`

**训练/测试集差异化处理：** 训练集用增强，测试集只用标准化。

对应代码：`step04/analyze.py` (数据增强分析), `step05/model_step5.py` (归一化对比)

---

### 1.4 混合精度训练（AMP）

使用 `torch.cuda.amp` 在 FP16/BF16 和 FP32 之间自动切换，显著减少显存占用并加速训练。

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch_data, batch_labels in dataloader:
    with autocast():
        outputs = model(batch_data)
        loss = criterion(outputs, batch_labels)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

对应代码：`step08/train_amp.py`

---

### 1.5 分布式训练（DDP / FSDP）

#### 1.5.1 分布式数据并行（DDP）

每个 GPU 持有完整模型副本，各自处理不同数据批次，梯度同步聚合。

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group(backend='nccl')
model = DDP(local_model, device_ids=[local_rank])
```

对应代码：`step07/main.py`, `step07/train.py`

#### 1.5.2 完全共享数据并行（FSDP）

将模型参数分片到多个 GPU，减少单卡显存压力，适合大模型训练。

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

model = FSDP(model, mixed_precision=True, cpu_offload=False)
```

对应代码：`step08/train_fsdp.py`

---

### 1.6 领域库

| 库 | 用途 | 核心组件 |
|----|------|----------|
| `torchvision` | 计算机视觉 | transforms, datasets (MNIST/CIFAR/ImageNet), models (ResNet/ViT) |
| `torchtext` | 自然语言处理 | datasets, vocab, embeddings |
| `torchaudio` | 音频处理 | datasets, transforms, models |
| `HuggingFace transformers` | 高级训练 API | Trainer, AutoModel, AutoTokenizer |

---

### 1.7 阶段总结：初级 → 中级达成条件

- [ ] 能从零训练一个 MLP 分类器（`step01`）
- [ ] 能构建模块化训练框架（`step02`）
- [ ] 能实现并训练 Vision Transformer（`step03`）
- [ ] 能设计数据增强 pipeline（`step04`）
- [ ] 能优化归一化和注意力模块（`step05`）
- [ ] 能深入理解 autograd 和梯度机制（`step06`）
- [ ] 能在多卡上训练分类器并收敛（`step07`）
- [ ] 能使用 AMP + FSDP 进行大规模训练（`step08`）
- [ ] 能构建数据工程 pipeline（`step09`）

**分界线**：能让一个模型从"跑不起来 → 跑得起来 → 收敛得不错"，并能解释原因。

---

## 第二阶段：中级 → 高级（对应 Step 10 ~ Step 20）

### 2.1 Transformer 深入

#### 2.1.1 注意力机制变体

| 变体 | 核心思想 | 复杂度 | 适用场景 |
|------|----------|--------|----------|
| **Multi-Head Attention** | 多组 QKV 并行注意力 | O(n²·d) | 标准 Transformer |
| **FlashAttention** | I/O 感知的精确注意力，tile 计算减少 HBM 访问 | O(n·d²) | 长序列训练 |
| **Linear Attention** | 用核函数近似 softmax，将复杂度降至线性 | O(n·d) | 超长序列 |
| **Sparse Attention** | 只计算局部/窗口内注意力 | O(n·w·d) | 长文档理解 |

**FlashAttention 核心原理：**
- 将注意力计算分 tile，保留在 SRAM 中而非反复读写 HBM
- 实现精确的 softmax（非近似），同时减少 10x 内存访问
- 对应论文：*Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention"*

#### 2.1.2 位置编码

| 编码方式 | 原理 | 优点 |
|----------|------|------|
| **绝对位置编码** | 可学习的 position embedding | 简单有效 |
| **RoPE (Rotary)** | 旋转矩阵编码相对位置 | 外推性好，当前主流 |
| **ALiBi** | 注意力偏置线性衰减 | 无需训练，支持任意长度 |
| **RelPos (CNN-based)** | 相对位置卷积编码 | 适用于 CNN 架构 |

对应代码：`step05/model_step5.py` (RoPE 实现)

#### 2.1.3 归一化技术

| 方法 | 公式 | 特点 |
|------|------|------|
| **BatchNorm** | 按 batch 归一化 | CNN 标准，小 batch 不稳定 |
| **LayerNorm** | 按特征维度归一化 | Transformer 标准 |
| **RMSNorm** | LayerNorm 简化版（无减均值） | 计算更高效，LLM 常用 |
| **GroupNorm** | 分组归一化 | 小 batch 视觉任务 |

---

### 2.2 大模型训练体系

#### 2.2.1 分布式训练进阶

| 技术 | 核心思想 | 显存节省 | 对应代码 |
|------|----------|----------|----------|
| **DDP** | 梯度同步 | ~1x（每卡完整模型） | `step07/` |
| **ZeRO-1** | 优化器状态分片 | ~3x | `step08/train_deepspeed.py` |
| **ZeRO-2** | 优化器 + 梯度分片 | ~9x | `step08/train_deepspeed.py` |
| **ZeRO-3** | 优化器 + 梯度 + 参数分片 | ~27x | `step08/train_deepspeed.py` |
| **FSDP** | PyTorch 原生全参数分片 | ~27x | `step08/train_fsdp.py` |

**ZeRO 分片原理：** 将模型状态（参数、梯度、优化器状态）切分到多个 GPU，通信采用 all-gather + all-reduce 模式。

#### 2.2.2 数据工程

| 环节 | 技术 | 说明 |
|------|------|------|
| **Tokenizer** | BPE, WordPiece, SentencePiece | 文本 → token ID 映射 |
| **数据清洗** | 去重、过滤低质文本、PII 脱敏 | 提升训练数据质量 |
| **数据混合** | 多语料按比例合并 | 平衡不同领域数据分布 |
| **长序列** | 滑动窗口、分段拼接 | 支持超长上下文训练 |

对应代码：`step09/test/download_oscar.py`, `step09/test/prepare_hf_corpus.py`

#### 2.2.3 预训练 → 微调全流程

| 阶段 | 技术 | 说明 |
|------|------|------|
| **预训练** | 自监督学习（Masked LM） | 从零学习语言表示 |
| **SFT** | 监督微调 | 用指令数据微调 |
| **RM** | 奖励模型训练 | 学习人类偏好排序 |
| **PPO** | 基于强化学习的对齐 | 用 RL 优化生成质量 |
| **DPO** | 直接偏好优化 | 无需单独 RM，直接优化 |

---

### 2.3 模型扩展方向

#### 2.3.1 MoE（Mixture of Experts）

```
输入 → Router → [Expert 1, Expert 2, ..., Expert N] → 加权组合 → 输出
```

| 组件 | 说明 |
|------|------|
| **Router** | 将输入路由到 Top-K 个专家 |
| **Expert** | 独立的 FFN 模块 |
| **Load Balancing** | 辅助损失确保专家负载均衡 |

对应代码：`step08/moe.py`

#### 2.3.2 Diffusion 模型

| 阶段 | 操作 |
|------|------|
| **前向过程** | 逐步添加高斯噪声：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε |
| **反向过程** | 训练 UNet 预测噪声 ε，逐步去噪生成图像 |
| **噪声调度** | 线性、cosine、DDPM 等多种 schedule |
| **采样器** | DDPM, DPM-Solver, Euler, LCMSampler |

#### 2.3.3 多模态模型

| 模型 | 模态组合 | 核心结构 |
|------|----------|----------|
| **CLIP** | 图像 + 文本 | 双编码器 + 对比学习 |
| **LLaVA** | 图像 + 文本 + LLM | 图像投影器 + 语言模型 |
| **Video Models** | 视频 + 文本 | 3D Conv / TimeSformer |

---

### 2.4 科研能力

| 能力 | 说明 |
|------|------|
| **Ablation Study** | 系统性移除组件，验证各部分贡献 |
| **可对比实验** | 固定随机种子、相同数据、相同硬件 |
| **实验报告** | 清晰记录配置、指标、结论 |
| **论文复现** | 选一篇新论文，完成代码复现 + 实验报告 |

---

### 2.5 阶段总结：中级 → 高级达成条件

- [ ] 能实现 FlashAttention 或 MoE 的精简版
- [ ] 能让 10 亿参数级模型稳定训练数天
- [ ] 能完成一个 RLHF 流程闭环
- [ ] 能训练一个可用的 Diffusion 小模型
- [ ] 能构造自己的训练语料 pipeline
- [ ] 能复现一篇新论文并写实验报告

**分界线**：能自己做结构级修改，能解释模型为什么收敛或不收敛，并能带别人做项目。

---

## 第三阶段：高级 → AI 科学家（对应 Step 21 ~ Step 36）

### 3.1 理论融合

#### 3.1.1 鲁棒优化

| 概念 | 说明 |
|------|------|
| **PAC-Bayes Bound** | 给出泛化误差的理论上界 |
| **对抗训练** | 训练时对输入添加扰动，提升鲁棒性 |
| **分布外检测** | 识别训练分布之外的输入 |

#### 3.1.2 能量景观（Energy Landscape）

| 概念 | 说明 |
|------|------|
| **Flat Minima** | 平坦最优解通常泛化更好 |
| **Loss Landscape 可视化** | 沿两个随机方向的损失曲面 |
| **Sharp vs Flat** | Sharp minima 对扰动敏感，flat minima 更稳健 |

#### 3.1.3 神经科学启发

| 方向 | 说明 |
|------|------|
| **Active Inference** | 智能体通过最小预测误差行动 |
| **World Model** | 在 latent space 中建模环境动力学 |
| **Predictive Coding** | 层级预测误差最小化 |

---

### 3.2 架构创新

#### 3.2.1 Transformer 替代理念

| 架构 | 核心思想 | 优势 |
|------|----------|------|
| **Mamba (SSM)** | 状态空间模型，线性复杂度 | 长序列推理极快 |
| **RWKV** | RNN 形式的注意力替代 | 推理串行，显存恒定 |
| **RetNet** | 保留式训练，递归式推理 | 兼顾训练并行和推理效率 |
| **Griffin** | 门控线性单元 + 频域卷积 | 高效替代注意力 |

#### 3.2.2 生成模型新范式

| 方法 | 说明 |
|------|------|
| **Flow Matching** | 直接学习从噪声到数据的流 |
| **Consistency Model** | 一步/少步生成，蒸馏自 Diffusion |
| **Score Matching** | 估计数据分布的梯度场 |

---

### 3.3 大规模系统

#### 3.3.1 集群训练

| 技术 | 说明 |
|------|------|
| **Slurm** | 集群作业调度器 |
| **Checkpoint Sharding** | 检查点分片存储和恢复 |
| **Fault Tolerance** | 断点续训，容错恢复 |
| **百卡模拟** | 小规模集群验证扩展性 |

#### 3.3.2 数据策略

| 方面 | 说明 |
|------|------|
| **数据再利用** | 多轮训练中的数据筛选和重采样 |
| **Token Distribution** | 建模 token 频率分布，优化采样 |
| **Billion-scale Corpus** | 十亿级语料库的处理 pipeline |

---

### 3.4 阶段总结：成为 AI 科学家的达成条件

- [ ] 能提出原创结构或训练框架
- [ ] 能训练 10B–100B 级模型
- [ ] 能写"方向级"论文
- [ ] 对模型行为有自己可验证的理论假设
- [ ] 具备"提问题 → 设计框架 → 实验验证 → 复现 → 推广"的完整链路

**分界线**：已经从"调模型的人"走到"发明模型的人"。

---

## 附录：工程化落地项目推荐

基于 [ai_grow_path.md](../plans/ai_grow_path.md) 的工程化落地项目推荐表，每个 Step 都有对应的现实项目：

| 阶段 | 核心技能 | 工程化落地项目推荐 |
|------|----------|-------------------|
| **Step 01** | MLP + MNIST | 手写数字识别 App（MNIST → 移动端分类器，PyTorch Mobile） |
| **Step 02** | 模块化训练框架 | 通用图像分类训练框架（支持 MNIST/CIFAR-10/ResNet/ViT 快速切换） |
| **Step 03** | Vision Transformer | 自定义 ViT 小样本图像分类（如 10 类商品识别），部署 Web demo |
| **Step 04** | 数据增强 | CIFAR-10 增强策略对比项目（准确率从 85% → 92%+） |
| **Step 05** | 归一化 + 注意力优化 | ViT + FlashAttention/RoPE 优化训练（收敛速度提升 30%+） |
| **Step 06** | PyTorch 核心机制 | 梯度调试可视化工具（Hook + 梯度流监控） |
| **Step 07** | DDP 分布式训练 | 多卡训练服务（FastAPI + DDP 推理集群） |
| **Step 08** | AMP + FSDP + MoE | 大模型训练基础设施（ZeRO/FSDP + 推理优化） |
| **Step 09** | 数据工程 | 自建语料 pipeline（下载 → 清洗 → Tokenizer → 混合） |
| **Step 10-20** | Transformer 深入 + 大模型训练 | LLM 微调平台（SFT + DPO + 推理服务一体化） |
| **Step 21-36** | 架构创新 + 大规模系统 | 多模态模型训练框架（Vision + Language + Audio 融合） |

---

## 对应项目目录速查

| 目录 | 内容 | 阶段 |
|------|------|------|
| `step01/` | MLP + MNIST 完整训练流程 | 初级 |
| `step02/` | 模块化训练框架（Trainer + checkpoint + TensorBoard） | 初级 |
| `step03/` | Vision Transformer 从零实现 | 初级 |
| `step04/` | torchvision.transforms 图像预处理体系 | 初级 |
| `step05/` | 归一化 + FlashAttention + RoPE | 初级 |
| `step06/` | PyTorch 核心机制深度理解（autograd/Hook/调度器） | 初级 |
| `step07/` | 分布式数据并行训练（DDP） | 初级 |
| `step08/` | 大规模训练（AMP / ZeRO / FSDP / MoE） | 初级→中级过渡 |
| `step09/` | 数据工程（tokenizer / 去重 / 混合 / 预处理） | 初级→中级过渡 |
| `action/` | 实战项目：运动检测与自动标注 | 初级 |

> 完整 36 步详细任务分解见 [ai_grow_path.md](../plans/ai_grow_path.md)。

---

## 💎 总结

AI 训练技术栈围绕以下核心展开：

1. **数据结构**：Tensor 是基础，支持 GPU 加速和自动求导
2. **训练机制**：Autograd 构建计算图，nn.Module 搭建模型，optim 更新参数
3. **数据管道**：Dataset/DataLoader 高效加载，transforms 预处理
4. **分布式**：DDP → FSDP → ZeRO，突破单卡显存限制
5. **大模型**：SFT / RLHF / DPO，从预训练到对齐的完整流程
6. **扩展架构**：MoE / Diffusion / 多模态，超越标准 Transformer
7. **科学方法**：Ablation / 可复现实验 / 理论分析

每个阶段都有明确的可验证产出，从"跑通一个 MLP"到"发明一个新架构"，形成完整的成长链路。
