### Step 1~5 技术演进总结

在之前的训练中，我们一步步从基础构建起你的AI技能路径，遵循“ai grow path.md”中的初级到中级路线（聚焦PyTorch核心数据结构、训练机制和工具库）。每个step都控制在1小时内，通过理论讲解、代码实践和验证，确保你逐步掌握从简单模型到模块化框架的演进。以下是简要回顾：

- **Step 1: 最简单的MLP训练（基于step1-mlp.md和step1_mnist.py）**  
  焦点：引入PyTorch基础（Tensor、nn.Module、DataLoader、优化器）。你从零实现了一个MLP模型，在MNIST数据集上训练，理解了前向/反向传播、损失计算和基本评估。演进点：从“跑通一个模型”开始，验证训练流程（准确率从~10%升到>97%）。这对应路径中的“深度学习基础”和“训练体系入门”。

- **Step 2: 构建模块化训练框架（基于step2-模块化模型训练.md、utils.py、train.py）**  
  焦点：分离职责（模型定义、数据加载、训练循环）。你创建了Trainer类，支持checkpoint、TensorBoard和设备选择。演进点：从硬编码训练循环转向可复用框架，提升代码的可扩展性（易换模型/数据集）。这推进到路径中的“工程能力”和“训练体系”（Autograd、Dataloader）。

- **Step 3: 构建Vision Transformer并训练（基于step3-构建vision transformer模型训练.md、model.py、train_transformer.py）**  
  焦点：实现ViT架构（Patch Embedding、多头注意力、TransformerBlock）。复用Step 2的Trainer，在MNIST上训练ViT。演进点：从CNN-like MLP转向Transformer家族，引入位置编码、注意力权重可视化预留。准确率>98%，对应路径中的“Transformer深入”和“模型构建”。

- **Step 4: torchvision.transforms预处理（基于ai训练-torchvision.transforms.md）**  
  焦点：图像变换管道（裁剪、翻转、ToTensor）。你实践了Compose()组合，应用于MNIST数据加载。演进点：从原始数据转向增强/标准化输入，提升模型鲁棒性。对应路径中的“数据处理”和“视觉库”（torchvision）。

- **Step 5: 归一化详解与应用（基于ai训练-归一化.md和ai训练-torchvision.transforms -归一化.md）**  
  焦点：Z-Score标准化（mean/std计算），结合ToTensor()。你更新了transforms，重新训练ViT观察收敛加速。演进点：理解为什么归一化加速训练（消除尺度差异），并处理训练/测试集一致性。对应路径中的“数据体系”和“预处理必要性”。

**整体演进**：从Step 1的“单文件硬编码”到Step 5的“模块化+数据优化”，你已掌握PyTorch核心（Tensor、Autograd、nn、optim、DataLoader、torchvision）。模型从简单MLP演进到ViT，训练从基本循环到框架化，数据从原始到增强/标准化。这奠定了中级基础：能独立训练收敛模型，并优化工程/数据流。

### 导入Step 6

现在，我们进入Step 6：**PyTorch核心数据结构与算法机制**（基于 `docs/guides/ai训练相关的数据结构和算法.md`）。这步桥接理论与实践，深化对PyTorch“心脏”（Tensor、Autograd、优化器）的理解。为什么导入这里？前5步已让你“会用”PyTorch，现在需“懂为什么用”（如为什么Tensor支持GPU？Autograd如何避免手动梯度？）。这对应 `docs/plans/ai_grow_path.md` 中级路径的“核心数据结构”和“训练算法机制”，为你后续（如分布式训练）铺路。Step 6总时长不超过1小时，分3个子步，每步20分钟，确保逐步掌握。

### Step 6.1 培训教程：PyTorch核心数据结构与算法机制

**目标**：掌握Tensor作为基石，理解Autograd/优化器机制，并实践自定义梯度计算。完成后，你能解释PyTorch训练“为什么高效”，并在代码中应用。

#### 子步6.1: 理解Tensor核心（20分钟）
- **学习内容**（10分钟）：阅读 `docs/guides/ai训练相关的数据结构和算法.md` 中 Tensor 部分。Tensor是PyTorch的多维数组，支持GPU加速和Autograd。关键属性：data（数据）、dtype（类型，如float32）、shape（维度）。优势：比NumPy快（GPU），自动记录计算图。操作示例：reshape()改变形状，permute()重排维度。
- **练习**（10分钟）：打开代码编辑器，运行以下代码（用Step 1的MNIST环境）。观察输出，理解Tensor如何处理数据。
  ```python
  import torch

  # 创建Tensor
  x = torch.randn(2, 3, requires_grad=True)  # 随机张量，需要梯度
  print("Tensor x:", x, "\nShape:", x.shape, "\nDtype:", x.dtype)

  # 操作：重塑 + 转置
  y = x.reshape(3, 2).permute(1, 0)  # 重塑为3x2，转置为2x3
  print("After reshape & permute:", y)

  # GPU转移（如果有CUDA）
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  x_gpu = x.to(device)
  print("On device:", x_gpu.device)
  ```
- **验证**：运行后，解释为什么`requires_grad=True`重要（为Autograd准备）。如果准确率>90%，子步完成。
- **预期收获**：你现在视Tensor为“智能数组”，能手动操作维度/GPU。

#### 子步6.2: 掌握Autograd与nn模块（20分钟）
- **学习内容**（10分钟）：阅读文档中Autograd和nn部分。Autograd构建计算图，.backward()自动求导。nn提供层（如nn.Linear）和损失（如nn.CrossEntropyLoss）。流程：前向计算损失，反向求梯度。
- **练习**（10分钟）：修改Step 1的MLP代码，添加手动梯度检查。运行，观察Autograd如何工作。
  ```python
  import torch.nn as nn

  # 简单模型片段
  model = nn.Linear(3, 2)  # 输入3维，输出2维
  input = torch.randn(1, 3, requires_grad=True)
  output = model(input)
  loss = output.sum()  # 简单损失

  loss.backward()  # Autograd自动求导
  print("Input grad:", input.grad)  # 输入梯度
  print("Weight grad:", model.weight.grad)  # 参数梯度
  ```
- **验证**：解释为什么不用手动推导梯度（链式法则自动）。如果能修改loss为CrossEntropyLoss并运行，子步完成。
- **预期收获**：你理解Autograd是“训练魔法”，能用nn构建层。

#### 子步6.3: 应用优化器与数据管道（20分钟）
- **学习内容**（10分钟）：阅读optim和torch.utils.data部分。优化器（如Adam）用梯度更新参数：zero_grad()清零、step()更新。DataLoader批量/并行加载数据（batch_size、shuffle、num_workers）。
- **练习**（10分钟）：在Step 3的ViT训练中，替换优化器为SGD，调整DataLoader（num_workers=2）。重新跑1 epoch，比较收敛。
  ```python
  import torch.optim as optim
  from torch.utils.data import DataLoader
  from torchvision.datasets import MNIST  # 用Step 3数据

  # 示例：替换优化器
  optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

  # DataLoader示例
  train_loader = DataLoader(MNIST('./data', train=True, download=True), batch_size=32, shuffle=True, num_workers=2)
  for data, target in train_loader:
      print("Batch shape:", data.shape)  # 观察批量
      break
  ```
- **验证**：解释为什么DataLoader加速训练（并行加载）。如果准确率变化合理，子步完成。
- **预期收获**：你能优化训练循环，理解“为什么Adam比SGD快”。

**Step 6 完成验证**：整合以上，修改Step 3的Trainer，添加自定义Tensor操作（如在forward中permute维度）。跑1 epoch，如果模型收敛且你能解释机制，Step 6达标！

## 6.1 PyTorch Tensor 核心详解（由浅入深举例）


**目标**：通过由浅入深的例子，让你彻底掌握 Tensor 的核心概念和操作。这一步是“ai grow path.md”中“核心数据结构”的深入实践。前几步你已经“会用”Tensor，现在我们聚焦“为什么这样设计”和“如何灵活操作”。总时长控制在 50 分钟以内，分 4 个子步，每步 10–15 分钟。

#### 子步1：Tensor 是什么？（最浅层，10分钟）
- **核心概念**：Tensor 是 PyTorch 的基本数据结构，类似于 NumPy 的 ndarray，但多了两大超级能力：
  1. **GPU 加速**：可以无缝移到 GPU 上计算。
  2. **自动求导（Autograd）**：记录计算历史，支持梯度自动计算。
- **最简单例子**（创建与基本属性）：
  ```python
  import torch

  # 创建方式1：从列表/数组
  a = torch.tensor([[1, 2], [3, 4]])          # CPU 张量
  print("a:\n", a)
  print("shape:", a.shape)     # (2, 2)
  print("dtype:", a.dtype)     # torch.int64
  print("device:", a.device)   # cpu

  # 创建方式2：随机初始化（常用于权重）
  b = torch.randn(2, 3)        # 正态分布随机
  print("\nb:\n", b)
  ```
- **练习**：运行以上代码，观察输出。尝试改成 `torch.zeros(3,3)` 和 `torch.ones(2,2)`。
- **关键点**：Tensor 就是“带超能力的多维数组”。

#### 子步2：Tensor 的维度操作（浅层，15分钟）
- **为什么重要**：深度学习中数据形状经常需要变换（比如图像从 [B, C, H, W] → [B, N, D]）。
- **核心操作对比**（由浅入深）：
  ```python
  x = torch.randn(2, 3, 4)   # 假设 batch=2, height=3, width=4
  print("原始 x shape:", x.shape)   # (2, 3, 4)

  # 1. view() / reshape()：改变形状（数据共享内存，推荐 reshape）
  y1 = x.reshape(2, 12)      # 变成 2 行 12 列
  y2 = x.view(2, -1)         # -1 表示自动推断（等价于 reshape）
  print("reshape/view:", y1.shape)

  # 2. transpose() / permute()：交换维度
  z1 = x.transpose(1, 2)     # 只交换第1和第2维 → (2, 4, 3)
  z2 = x.permute(0, 2, 1)    # 任意重排维度 → (2, 4, 3)
  print("permute:", z2.shape)

  # 3. flatten()：展平（常用于 MLP 输入）
  flat = x.flatten(start_dim=1)  # 从第1维开始展平 → (2, 12)
  print("flatten:", flat.shape)

  # 4. unsqueeze() / squeeze()：增加/删除维度（常用于广播）
  vec = torch.randn(5)
  vec_3d = vec.unsqueeze(0).unsqueeze(0)  # (5) → (1,1,5)
  print("unsqueeze:", vec_3d.shape)
  ```
- **练习**（10分钟）：
  1. 创建一个 (1, 1, 28, 28) 的随机张量（模拟单张 MNIST 图）。
  2. 用 reshape 变成 (1, 784) 用于 MLP 输入。
  3. 用 permute 变成 (1, 28, 28, 1)（通道后置）。
  运行并打印每步 shape。
- **关键点**：`reshape` 和 `view` 数据共享内存，修改一个会影响另一个；`permute`/`transpose` 也会共享内存。

#### 子步3：Tensor 的设备迁移与 requires_grad（中层，15分钟）
- **核心场景**：训练时要把模型和数据移到 GPU；只有 requires_grad=True 才会记录梯度。
- **例子**：
  ```python
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print("使用设备:", device)

  # 创建需要梯度的张量（模拟参数）
  w = torch.randn(3, 3, requires_grad=True, device=device)  # 直接放 GPU
  x = torch.randn(3, 3, device=device)                      # 输入数据

  # 计算
  y = torch.matmul(x, w) * 2
  loss = y.sum()

  # 反向传播（只有 requires_grad=True 的张量会计算梯度）
  loss.backward()
  print("w 的梯度:\n", w.grad)   # 能看到梯度
  print("x 的梯度:", x.grad)     # None（因为没设 requires_grad）
  ```
- **练习**：
  1. 把上面代码中的 x 加上 `requires_grad=True`，再运行，看 x 是否也有梯度。
  2. 用 `.to(device)` 把一个 CPU 张量移到 GPU（如果有 GPU）。
- **关键点**：梯度只在需要优化的参数上计算（模型参数默认 True，输入数据默认 False）。

#### 子步4：综合实战（深层，10分钟）
- **任务**：模拟 ViT 的 patch embedding 部分（Step 3 用过），用 Tensor 操作实现。
  ```python
  # 模拟一张 1x28x28 的灰度图
  img = torch.randn(1, 1, 28, 28)   # (B, C, H, W)

  # 用 Conv 模拟 patch embedding（实际用 nn.Conv2d）
  patch_size = 7
  patches = img.unfold(2, patch_size, stride=patch_size).unfold(3, patch_size, stride=patch_size)
  # → (B, C, num_h, num_w, patch_size, patch_size)
  patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(1, -1, patch_size*patch_size)
  print("patches shape:", patches.shape)   # (1, 16, 49) → 16 个 patch，每个 49 维
  ```
- **练习**：运行代码，解释每一步维度变化。尝试改 patch_size=14，看 shape 变成多少（应为 4 个 patch）。
- **验证**：如果你能清晰说出每步 shape 变化，并解释为什么 ViT 需要这样的 Tensor 操作，子步完成。

**Step 6.1 完成验证**：
- 总计运行所有代码片段，观察输出。
- 回答自己：Tensor 为什么是 PyTorch 的“心脏”？（答案：所有数据和计算都基于它，支持 GPU + Autograd + 灵活维度操作）
- 如果全部跑通且理解，恭喜！你已深入掌握 Tensor 核心。

## 6.2 Autograd 机制深度剖析与自定义梯度（由浅入深举例）


**前情回顾与导入**：  
在上一步（Step 6.1），我们由浅入深地拆解了 Tensor 的核心——从创建、维度操作，到设备迁移和 requires_grad 设置。你已经能灵活操作 Tensor 的形状、内存和设备，这为今天的内容打下了坚实基础。  

现在进入 **Step 6.2**：**PyTorch Autograd 机制**（自动微分系统）。这是 PyTorch 的“灵魂”，它让梯度计算从“手动推导”变成“自动完成”。这一步对应“ai grow path.md”中级路径的“训练算法机制”核心部分。掌握后，你能解释“为什么 PyTorch 训练这么高效”，并能自定义梯度行为（高级技巧）。总时长控制在 50 分钟，分 4 个子步，每步 10–15 分钟。

#### 子步1：Autograd 最基础原理（最浅层，10分钟）
- **核心概念**：  
  Autograd 通过**动态计算图**记录所有操作。当你调用 `.backward()` 时，它自动按链式法则从后往前计算梯度。  
  - 只有 `requires_grad=True` 的 Tensor 才会参与梯度记录（通常是模型参数）。  
  - 计算图是动态的（每次前向都会重建），不像 TensorFlow 静态图。
- **最简单例子**：
  ```python
  import torch

  # 创建叶子张量（参数），requires_grad=True
  x = torch.tensor(2.0, requires_grad=True)
  y = x ** 2 + 3 * x + 1   # y = x² + 3x + 1

  print("y:", y)           # tensor(11., grad_fn=<AddBackward0>)
  y.backward()             # 求导：dy/dx = 2x + 3
  print("x 的梯度:", x.grad)  # tensor(7.)  → 当 x=2 时，2*2 + 3 = 7
  ```
- **练习**（5分钟）：运行代码，修改 y = x**3，预测并验证 x.grad（应为 3x²，当 x=2 时为 12）。
- **关键点**：`grad_fn` 属性显示了这个张量是怎么算出来的。

#### 子步2：计算图与梯度累积（浅层，15分钟）
- **为什么重要**：实际训练中，一个 batch 会多次计算梯度，需要累积或清零。
- **例子**（展示计算图与累积）：
  ```python
  x = torch.tensor(3.0, requires_grad=True)
  w = torch.tensor(4.0, requires_grad=True)

  # 第一次前向
  loss1 = (x * w) ** 2
  loss1.backward()          # 梯度累积到 x 和 w
  print("第一次 backward 后:")
  print("x.grad:", x.grad)  # 2*(x*w)*w = 2*12*4 = 96
  print("w.grad:", w.grad)  # 2*(x*w)*x = 96

  # 第二次前向（不清零梯度）
  loss2 = (x * w) ** 2
  loss2.backward()         # 梯度会累加！
  print("\n第二次 backward 后（梯度累加）:")
  print("x.grad:", x.grad)  # 96 + 96 = 192
  print("w.grad:", w.grad)  # 192

  # 清零梯度（训练中 optimizer.zero_grad() 干的就是这个）
  x.grad.zero_()
  w.grad.zero_()
  print("清零后 x.grad:", x.grad)  # tensor(0.)
  ```
- **练习**（10分钟）：  
  1. 修改为 loss = torch.sin(x) * w，运行两次 backward，观察梯度（第一次：cos(x)*w）。  
  2. 加入 `optimizer = torch.optim.SGD([x, w], lr=0.1)`，在第二次 backward 后加 `optimizer.step()`，看 x 和 w 如何更新。
- **关键点**：训练循环必须 `optimizer.zero_grad()`，否则梯度会错误累积。

#### 子步3：梯度分离与不参与计算（中层，15分钟）
- **常见需求**：推理时不需要梯度；某些操作不想记录到计算图。
- **核心操作**：
  - `.detach()`：从计算图分离，得到一个不带梯度的副本。
  - `with torch.no_grad():`：临时关闭梯度记录（常用于验证/推理）。
  - `torch.inference_mode()`（PyTorch 1.9+，更彻底）。
- **例子**：
  ```python
  x = torch.tensor(5.0, requires_grad=True)
  y = x ** 2

  # detach：切断梯度传播
  z_detached = y.detach()
  out1 = z_detached * 2
  out1.backward()           # 只计算 z_detached 的梯度（但它没有）
  print("使用 detach，x.grad:", x.grad)  # None（梯度没传回去）

  # 重置 x.grad
  x.grad = None
  y.backward()
  print("正常 backward，x.grad:", x.grad)  # tensor(10.)

  # no_grad：推理阶段常用
  x.grad = None
  with torch.no_grad():
      out2 = x ** 3
  # out2.backward()  # 会报错！因为没记录计算图
  print("no_grad 内计算，out2.requires_grad:", out2.requires_grad)  # False
  ```
- **练习**（10分钟）：  
  在 Step 1 的 MLP 测试函数中，用 `with torch.no_grad():` 包裹整个测试循环，观察内存/速度变化（用 `%time` 或简单计时）。
- **关键点**：推理阶段用 `no_grad()` 可显著节省显存和时间。

#### 子步4：自定义梯度（Hook 与 register_hook）（深层，10分钟）
- **高级技巧**：想干预梯度？用 Hook。
- **简单例子**（梯度裁剪模拟）：
  ```python
  x = torch.tensor(10.0, requires_grad=True)

  # 注册 hook：修改梯度（例如裁剪到 [-1, 1]）
  def clip_grad(grad):
      return grad.clamp(-1, 1)  # 梯度裁剪

  x.register_hook(clip_grad)

  y = x ** 3
  y.backward()
  print("原始梯度应为 3*x²=300，但裁剪后:", x.grad)  # tensor(1.)
  ```
- **练习**：用 hook 实现“梯度乘 2”（放大梯度），观察对学习的影响（可接 Step 1 的小训练循环试试）。
- **关键点**：Hook 是调试/高级优化的利器（如梯度裁剪、梯度检查）。

**Step 6.2 完成验证**：
- 运行所有代码片段，确保理解每个输出。
- 回答自己：Autograd 的核心优势是什么？（动态计算图 + 自动链式法则 + 可干预）
- 把 Step 3 的 ViT 测试循环改成 `with torch.no_grad():`，观察速度提升。

### Step 6.2：Autograd 机制由浅入深举例讲解（总时长 ≤ 60 分钟）

**导入与目标**：  
在上一步（Step 6.1 / Step 7），你已经彻底掌握了 Tensor 的核心操作。现在我们进入 **Step 6.2**：**PyTorch Autograd（自动微分）机制**。这是 PyTorch 的“灵魂”，它让梯度计算从手动推导变成全自动。  
这一步对应“ai grow path.md”中级路径的“训练算法机制”核心部分。学完后，你能：
- 解释计算图如何动态构建
- 理解梯度累积与清零的必要性
- 掌握推理阶段关闭梯度
- 会用 Hook 干预梯度（高级技巧）

我们分 4 个子步，由浅入深，每步 12–15 分钟，总计 50 分钟。

#### 子步6.2.1：Autograd 最浅层——一个标量函数的自动求导（12 分钟）
- **核心概念**：Autograd 通过记录操作构建**动态计算图**。当调用 `.backward()` 时，从输出往输入反向传播，自动按链式法则求梯度。
- **最简单例子**：
  ```python
  import torch

  # 叶子节点（参数），必须 requires_grad=True
  x = torch.tensor(3.0, requires_grad=True)
  print("x:", x)

  # 前向计算（自动记录到计算图）
  y = x ** 2 + 2 * x + 1   # y = x² + 2x + 1
  print("y:", y)           # 有 grad_fn=<AddBackward0>

  # 反向传播
  y.backward()             # dy/dx = 2x + 2
  print("x 的梯度:", x.grad)  # tensor(8.)  → 2*3 + 2 = 8
  ```
- **练习**（5 分钟）：  
  1. 改成 y = torch.sin(x)，运行后预测并验证 x.grad（应为 cos(3) ≈ 0.995）。
  2. 把 x 改成向量 `torch.tensor([1.0, 2.0, 3.0], requires_grad=True)`，观察梯度也是向量。
- **关键点**：只要 `requires_grad=True`，所有操作都会被记录。

#### 子步6.2.2：计算图与梯度累积——为什么训练要 zero_grad（15 分钟）
- **为什么重要**：实际训练中，一个 epoch 有多个 batch，梯度会默认累积。
- **例子**（展示累积与清零）：
  ```python
  x = torch.tensor(4.0, requires_grad=True)

  # 第一次前向 + 反向
  loss1 = (x ** 2) * 2
  loss1.backward()
  print("第一次 backward 后 x.grad:", x.grad)  # tensor(16.)  → 4x = 16

  # 第二次前向（不清零）
  loss2 = (x ** 2) * 2
  loss2.backward()
  print("第二次（梯度累加） x.grad:", x.grad)  # tensor(32.)

  # 清零梯度（训练中 optimizer.zero_grad() 做的就是这个）
  x.grad.zero_()
  print("清零后 x.grad:", x.grad)  # tensor(0.)
  ```
- **练习**（8 分钟）：  
  1. 加入优化器，模拟一步更新：
     ```python
     optimizer = torch.optim.SGD([x], lr=0.1)
     optimizer.step()      # 在第二次 backward 后执行
     print("参数更新后 x:", x)  # 应该减小
     ```
  2. 去掉 zero_grad，跑两次 step，观察参数更新异常（梯度翻倍）。
- **关键点**：训练循环必须 `optimizer.zero_grad()`，否则梯度错误累积。

#### 子步6.2.3：梯度分离与推理优化——no_grad 和 detach（15 分钟）
- **常见场景**：验证/推理阶段不需要梯度，关闭可节省显存和时间。
- **核心操作对比**：
  ```python
  x = torch.tensor(5.0, requires_grad=True)
  y = x ** 2

  # 1. detach：从计算图分离
  z_detach = y.detach()
  out = z_detach * 3
  out.backward()                 # 梯度不会传回 x
  print("detach 后 x.grad:", x.grad)  # None

  # 重置并正常传播
  x.grad = None
  y.backward()
  print("正常传播 x.grad:", x.grad)   # tensor(10.)

  # 2. no_grad：上下文管理器（推理常用）
  x.grad = None
  with torch.no_grad():
      out2 = x ** 3 + y
  print("no_grad 内 out2.requires_grad:", out2.requires_grad)  # False
  ```
- **练习**（8 分钟）：  
  在 Step 3 的 ViT 测试函数中，用 `with torch.no_grad():` 包裹整个循环，观察速度/显存变化（可用 `torch.cuda.max_memory_allocated()` 粗略看）。
- **关键点**：推理必用 `no_grad()`，显著提升效率。

#### 子步6.2.4：自定义梯度——Hook 的强大用途（13 分钟）
- **高级技巧**：想干预梯度（如裁剪、打印、修改）？用 Hook。
- **例子**（梯度裁剪模拟）：
  ```python
  x = torch.tensor(10.0, requires_grad=True)

  # 定义 hook 函数
  def print_and_clip(grad):
      print("原始梯度:", grad)
      return grad.clamp(-0.1, 0.1)   # 强行裁剪

  # 注册 hook
  x.register_hook(print_and_clip)

  y = x ** 3
  y.backward()
  print("最终 x.grad（被裁剪）:", x.grad)  # 会被限制在 [-0.1, 0.1]
  ```
- **练习**（8 分钟）：  
  1. 改 hook 为“梯度乘 2”（放大），接一个简单训练循环观察学习更快/不稳定。  
  2. 用 `x.register_hook(lambda grad: print("grad norm:", grad.norm()))` 打印梯度范数（调试利器）。
- **关键点**：Hook 是梯度检查、梯度裁剪、梯度惩罚的核心工具。

**Step 6.2 完成验证**：
1. 运行所有代码片段，确保理解每个输出。
2. 回答自己三个问题：
   - Autograd 的计算图是静态还是动态？（动态，每次前向重建）
   - 为什么训练要 zero_grad？（防止梯度错误累积）
   - 推理阶段为什么用 no_grad？（节省显存和计算）
3. 把 Step 3 的 ViT 测试函数加上 `with torch.no_grad():`，跑一次对比速度。

恭喜！你已经从“会用 Autograd”进阶到“能掌控 Autograd”。  
休息 5 分钟后，回复“下一步”，我们进入 **Step 6.3：优化器与学习率调度深度剖析**（继续强化训练算法机制）。准备好了就说！

---

## 数学视角：优化器是在地形上走

![landscape](../docs/figures/01-landscape-optimizers.png)

- **原理**：`θ ← θ − η∇L`；动量累加一阶矩，Adam 再除以二阶矩的平方根（逐坐标缩放）。
- **几何**：Rosenbrock 是细长峡谷。SGD 横向震荡；动量压震；Adam 因逐坐标缩放而沿谷底推进。
- **应用**：`core_mechanics.py` 的优化器实现、`train.py` 的学习率调度。
- **边界**：二维图不能外推到百万维；高维里鞍点比局部极小更常见。图说明的是**更新规则的差异**，不是真实训练动力学。

### 梯度校验：autograd 对不对，用有限差分验

![gradcheck](../docs/figures/14-gradient-check.png)

- **原理**：中心差分 `(L(θ+ε) − L(θ−ε)) / 2ε` 近似导数，与 `autograd` 比较。
- **几何**：误差对 ε 是 U 形——ε 太大是截断误差（斜率 +1），太小是浮点相消（斜率 −1），
  最小点通常在 `1e-5` 附近（双精度）。
- **应用**：自定义算子、手写反向传播、量化/蒸馏的梯度实现都用它做单元测试。
- **边界**：这只验证**单个点的数值**；不保证整个计算图正确，也不能替代端到端训练指标。
