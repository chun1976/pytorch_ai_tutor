# Step 6｜PyTorch 核心机制（简单易学版）

> **一句话目标**：搞清楚 PyTorch 是怎么“算的、算谁的梯度、怎么更新参数”。
>
> 关键词只有三个：**Tensor → Autograd → Optimizer**。

这一步不是为了写更多代码，而是为了**不再迷信框架**。

---

## 一、你已经站在哪了？（30 秒定位）

在 Step 1–5，你已经做到：
- 模型能跑
- loss 会降
- accuracy 能涨

但有三个问题如果答不上来，说明“会用但不懂”：
- Tensor 和 NumPy 数组本质差在哪？
- backward 到底是怎么算梯度的？
- optimizer.step() 究竟改了什么？

**Step 6 就是专门补这三个洞。**

---

## 二、总览图（先看结构，再学细节）

```
数据 ──▶ Tensor ──▶ 前向计算 ──▶ loss
                           │
                           ▼
                      Autograd
                           │
                           ▼
                     参数梯度 grad
                           │
                           ▼
                    Optimizer.step()
```

记住一句话：
> **Tensor 负责装数据，Autograd 负责算梯度，Optimizer 负责改参数。**

---

## 三、Step 6.1｜Tensor：带超能力的数组（20 分钟）

### 1️⃣ Tensor 是什么

Tensor = NumPy 数组 + 两个外挂：
- 能上 GPU
- 能自动求导

```python
x = torch.randn(2, 3, requires_grad=True)
print(x.shape, x.dtype, x.device)
```

**你只需要记住**：
- 模型参数：`requires_grad=True`
- 普通数据：默认 False

---

### 2️⃣ Tensor 最常用的 5 个形状操作

只学真正高频的：

```python
x = torch.randn(2, 3, 4)

x.reshape(2, 12)     # 改形状
x.permute(0, 2, 1)  # 换维度顺序
x.flatten(1)        # 展平（喂 MLP）
x.unsqueeze(0)      # 加维度
x.squeeze()         # 去维度
```

**核心心法**：
> 看不懂模型，99% 是 shape 没理清。

---

### 3️⃣ GPU 迁移（只记这一句）

```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
x = x.to(device)
model = model.to(device)
```

模型和数据 **必须在同一设备**。

---

## 四、Step 6.2｜Autograd：梯度是怎么算出来的（20 分钟）

### 1️⃣ 最小例子（必须会）

```python
x = torch.tensor(2.0, requires_grad=True)
y = x**2 + 3*x
y.backward()
print(x.grad)  # 2x + 3 = 7
```

你不用手算，是因为：
> PyTorch 在前向时偷偷记了一棵「计算树」。

---

### 2️⃣ 梯度会“累加”是个坑

```python
y.backward()
y.backward()
print(x.grad)  # 翻倍了
```

**训练循环必做一件事**：
```python
optimizer.zero_grad()
```

否则模型会学疯。

---

### 3️⃣ 推理一定要关梯度

```python
with torch.no_grad():
    output = model(x)
```

不开：
- 更慢
- 更占显存
- 没任何好处

---

## 五、Step 6.3｜Optimizer：参数是怎么被“拧动”的（15 分钟）

### 1️⃣ Optimizer 干的唯一一件事

```python
for p in model.parameters():
    p -= lr * p.grad
```

Adam、SGD、RMSProp **只是拧法不同**。

---

### 2️⃣ 最小训练循环（记住这个模板）

```python
for data, target in loader:
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    loss.backward()
    optimizer.step()
```

所有 PyTorch 训练，本质都没超出这 6 行。

---

## 六、你现在“真正懂了什么”？（自检清单）

如果你现在能 **不看资料** 回答下面问题，Step 6 就过关了：

- 为什么只有参数需要 requires_grad？
- backward 为什么能自动算梯度？
- 为什么每个 batch 要 zero_grad？
- no_grad 用在训练还是测试？
- optimizer.step() 改的是谁？

答不顺，回对应小节再看一遍。

---

## 七、一句狠话总结（不糖衣）

> **Tensor 不懂，模型只是在“玄学跑”；Autograd 不懂，调参全靠蒙；Optimizer 不懂，loss 降了你也不知道为什么。**

Step 6 结束后，你才算真正“入门 PyTorch 内功”。

下一步，才配谈：
- Transformer 优化
- FlashAttention
- 大模型训练

