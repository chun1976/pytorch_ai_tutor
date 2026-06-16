明白了！你提到的 **Step 1** 是指使用 `step1_mnist.py` 脚本实现的一个最简单的多层感知机（MLP, Multi-Layer Perceptron）模型，用于在 MNIST 数据集上进行训练。

下面是一个典型的 `step1_mnist.py` 可能包含的内容概要（基于 PyTorch 或 TensorFlow/Keras 的常见实现），供你参考或对比：

---

### 🧠 Step 1: 最简单的 MLP 训练 MNIST（PyTorch 示例）

```python
# step1_mnist.py (PyTorch 版)
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# 超参数
input_size = 28 * 28
hidden_size = 128
num_classes = 10
num_epochs = 5
batch_size = 100
learning_rate = 0.001

# MNIST 数据集
transform = transforms.ToTensor()
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = torchvision.datasets.MNIST(root='./ data', train=False, transform=transform)

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# 模型定义：简单 MLP
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.view(-1, input_size)  # 展平图像
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = MLP(input_size, hidden_size, num_classes)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# 训练循环
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

# 测试准确率
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f'Accuracy on test set: {100 * correct / total:.2f}%')
```

---

### ✅ 这个 Step 1 的特点：

- **模型结构极简**：仅包含一个隐藏层（如 128 个神经元）。
- **输入为展平后的 28×28=784 维向量**。
- **没有使用卷积、批归一化、Dropout 等高级技巧**。
- **目标是验证训练流程是否跑通**，作为后续更复杂模型（如 CNN、ResNet 等）的基线。

**TensorBoard** 是 TensorFlow 官方提供的可视化工具，但 **同样广泛用于 PyTorch 项目**（通过 `torch.utils.tensorboard` 模块）。它可以帮助你实时监控训练过程中的各种指标（如 loss、accuracy）、模型结构、权重分布、图像数据等。

---

## 🧰 在 PyTorch 中使用 TensorBoard 的基本流程

### 1. **安装依赖**
确保已安装 `tensorboard`（通常随 PyTorch 或 TensorFlow 安装）：
```bash
pip install tensorboard
# 如果未安装 PyTorch，也需安装：
pip install torch torchvision
```

---

### 2. **在训练代码中记录日志**

```python
from torch.utils.tensorboard import SummaryWriter

# 创建 writer（日志保存到 runs/ 目录）
writer = SummaryWriter('runs/experiment_1')

for epoch in range(num_epochs):
    # ... 训练代码 ...
    train_loss = ...      # 当前 epoch 的 loss
    train_acc = ...       # 当前 epoch 的 accuracy
    val_loss = ...
    val_acc = ...

    # 记录标量（scalar）：loss, accuracy 等
    writer.add_scalar('Loss/train', train_loss, epoch)
    writer.add_scalar('Accuracy/train', train_acc, epoch)
    writer.add_scalar('Loss/val', val_loss, epoch)
    writer.add_scalar('Accuracy/val', val_acc, epoch)

    # 可选：记录模型计算图（第一次运行时）
    if epoch == 0:
        writer.add_graph(model, input_to_model)  # 需要示例输入

# 关闭 writer
writer.close()
```

> ✅ **关键点**：
> - `add_scalar(tag, value, step)`：记录随时间（step）变化的标量值。
> - 日志默认保存在 `runs/` 文件夹下，可自定义路径。
> - `add_graph()` 可视化模型结构（需提供 dummy input）。

---

### 3. **启动 TensorBoard 查看可视化**

在终端运行：
```bash
tensorboard --logdir=runs
```

然后在浏览器打开：  
👉 [http://localhost:6006](http://localhost:6006)

你将看到：
- 实时更新的 **loss / accuracy 曲线**
- 模型结构图（Graphs 标签页）
- 权重/梯度分布（如果记录了 histograms）
- 图像、文本、嵌入等（高级功能）

---

## 📊 常见记录内容示例

| 功能 | 代码示例 |
|------|--------|
| **标量（Scalar）** | `writer.add_scalar('Loss/train', loss, epoch)` |
| **图像（Image）** | `writer.add_image('input', img_grid, epoch)` |
| **直方图（Histogram）** | `writer.add_histogram('weights/layer1', model.layer1.weight, epoch)` |
| **模型图（Graph）** | `writer.add_graph(model, dummy_input)` |
| **嵌入（Embedding）** | `writer.add_embedding(features, metadata=labels)` |

---

## 🔍 实用技巧

1. **多实验对比**：  
   将不同实验的日志放在 `runs/exp_A`, `runs/exp_B`，TensorBoard 会自动对比曲线。

2. **避免写入太频繁**：  
   不必每个 batch 都记录，可每 N 步或每个 epoch 记录一次。

3. **清理旧日志**：  
   TensorBoard 会加载 `--logdir` 下所有子目录，建议定期清理不用的 run。

4. **远程服务器使用**：  
   若在远程服务器训练，可通过 SSH 端口转发访问：
   ```bash
   ssh -L 6006:localhost:6006 user@server
   ```

---

## ❓常见问题

**Q：PyTorch 和 TensorFlow 的 TensorBoard 冲突吗？**  
A：不会。PyTorch 使用相同的日志格式，完全兼容。

**Q：如何记录 aux_loss？**  
A：和主 loss 一样记录即可：
```python
writer.add_scalar('Loss/aux', aux_loss, epoch)
```

**Q：能否在 Jupyter Notebook 中显示？**  
A：可以！使用 `%load_ext tensorboard` + `%tensorboard --logdir=runs`（需支持）。

---

如果你有具体的训练代码或想可视化的内容（比如想画 loss 曲线、看模型结构），我可以帮你写出对应的 TensorBoard 集成代码！