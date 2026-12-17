# Step 01：从零实现 MLP 并在 MNIST 上训练

**目标**：用一个 ~190 行的脚本走通 PyTorch 最核心的训练闭环：数据 → 模型 → 损失 → 反向传播 → 参数更新 → 评估 → 保存。

**前置**：会 Python；了解张量、矩阵乘法即可。不需要任何深度学习经验。

---

## 1. 这个脚本训练什么

- 数据集：MNIST（6 万张 28×28 灰度手写数字，10 类）；
- 模型：两层隐藏层的多层感知机（MLP）：

```
(B, 1, 28, 28) → Flatten → Linear(784, 512) → ReLU
              → Linear(512, 256) → ReLU → Linear(256, 10) → logits
```

- 参数量：`784*512+512` + `512*256+256` + `256*10+10` = **535,818**；
- 损失：`nn.CrossEntropyLoss()`（内部已完成 LogSoftmax，模型输出必须是 logits）；
- 优化器：Adam，默认 `lr=1e-3`，batch 64，15 个 epoch。

为什么先学 MLP？它是后面所有结构（ViT、GPT、MoE）的最小积木：`nn.Module`、`forward`、
`zero_grad → forward → loss → backward → step` 这四步在 Step 23/29 的训练循环里完全一样。

---

## 2. 代码走读（对应 `mlp_tutorial.py`）

### 2.1 数据与归一化

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
```

- `ToTensor()`：PIL `uint8` [0,255] → float [0,1]，形状 `(H,W)` → `(1,H,W)`；
- `Normalize`：减均值除标准差，用 MNIST 全局统计量 `μ=0.1307`、`σ=0.3081`；
  不归一化时梯度尺度不一致，需要更小的学习率或更久才收敛。

### 2.2 模型定义

```python
class MLP(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=512, num_classes=10):
        super().__init__()
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flat(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)          # logits, 不经过 softmax
```

注意：`forward` 返回的是未归一化分数（logits）；`nn.CrossEntropyLoss` 会自己做
`log_softmax + NLL`。如果在模型里再加 softmax，等于做了两次，准确率会明显变差。

### 2.3 一个训练 step 的四个动作

```python
optimizer.zero_grad()            # 1. 清空上一步积累的梯度
output = model(data)            # 2. 前向
loss = criterion(output, target) # 3. 损失
loss.backward()                 # 4. 反向传播，把梯度写到 param.grad
optimizer.step()                # 5. 按梯度更新参数
```

`torch.no_grad()` 用于评估阶段：不构建计算图，省显存、更快。

### 2.4 评估与保存

```python
correct += pred.eq(target).sum().item()
acc = 100. * correct / len(test_loader.dataset)
```

每个 epoch 在测试集上评估；当 `acc > best_acc` 时保存：
`checkpoints/best_mlp.pth`，内容为 `epoch / model_state_dict / acc / args`。

---

## 3. 运行

```bash
cd step01
CUDA_VISIBLE_DEVICES="" python mlp_tutorial.py --epochs 15 --lr 1e-3 --batch-size 64
```

第一次运行会下载 MNIST 到 `./data/`（约 10 MB）。CPU 上约 10–30 秒/轮，15 轮后测试准确率 **>97%**。

预期末行：

```
训练完成！最佳测试准确率: 98.xx% | 总耗时: xx.x s
模型已保存: checkpoints/best_mlp.pth
```

---

## 4. 文件关系

| 文件 | 作用 |
|---|---|
| `mlp_tutorial.py` | 主脚本（本教程讲的就是它） |
| `mlp_tutorial.py-explain.py` | 同一逻辑的详细中文注释版 |
| `mlp.py` | 独立小实验：2 维合成数据 + SGD + 训练曲线可视化（不被 tutorial 导入） |
| `tests/test_step01_mlp.py` | 校验 `mlp.py` 的模型形状、参数量与训练循环 |

---

## 5. 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| 准确率只有 ~10% | 忘记 `Normalize` 或模型里多加 softmax | 检查 transform 与输出层 |
| 显存不足 / 太慢 | batch 太大或在无 GPU 机器上跑 | 降 `--batch-size` 或设 `CUDA_VISIBLE_DEVICES=""` |
| loss 变成 NaN | 学习率过大 | 从 `1e-3` 降到 `1e-4` |
| 下载 MNIST 失败 | 网络中断 | 删除半成品目录 `data/MNIST/` 重试 |

---

## 6. 与下一步的衔接

Step 01 的所有逻辑都写在一个脚本里。Step 02 把训练循环抽成 `Trainer` 类，加入
`checkpoint` 自动续训与 TensorBoard 记录；再往后 Step 03 只替换模型为 ViT，
Step 12 替换为 GPT——**训练循环的骨架保持不变**。

数学视角：[docs/math/01-mlp-decision-boundary.md](../docs/math/01-mlp-decision-boundary.md)
