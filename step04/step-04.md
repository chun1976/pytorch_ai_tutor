# Step 04：torchvision.transforms 图像预处理体系

数据预处理是深度学习中最容易被低估但最关键的一环。**"garbage in, garbage out"** ——数据质量直接决定模型上限。

---

## 一、torchvision.transforms 是什么？

`torchvision.transforms` 是一个包含多种图像变换函数的模块。每个变换是一个可调用对象（callable），可以作用于 `PIL.Image` 或 `torch.Tensor`。

### 核心概念

1. **Compose** — 将多个变换组合成一个流水线
2. **几何变换** — 裁剪、翻转、旋转、仿射变换
3. **颜色变换** — 亮度、对比度、饱和度、色调
4. **标准化** — `ToTensor` + `Normalize`

### 典型使用

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

> **关键规则：顺序不能错！** `ToTensor()` 必须在 `Normalize()` 之前。

---

## 二、核心变换详解

### 1. 归一化（Normalize）

将像素值从 `[0, 1]` 或 `[0, 255]` 映射到接近标准正态分布的范围。

```python
# MNIST 单通道灰度图
transforms.Normalize((0.1307,), (0.3081,))

# ImageNet 三通道 RGB
transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
```

公式：`output = (input - mean) / std`

**为什么需要归一化？** 加速训练收敛，避免梯度爆炸或消失。

### 2. 裁剪（Cropping）

```python
# 中心裁剪
transforms.CenterCrop(224)

# 随机裁剪
transforms.RandomCrop(224, padding=4)

# 随机缩放裁剪（ImageNet 标准）
transforms.RandomResizedCrop(224, scale=(0.08, 1.0))
```

### 3. 翻转（Flipping）

```python
# 水平翻转（50% 概率）
transforms.RandomHorizontalFlip()

# 垂直翻转
transforms.RandomVerticalFlip()
```

### 4. 旋转（Rotation）

```python
# 随机旋转 ±15 度
transforms.RandomRotation(15)

# 随机仿射变换（旋转 + 平移 + 缩放）
transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1))

# 随机透视变换
transforms.RandomPerspective(distortion_scale=0.3, p=0.5)
```

### 5. 颜色变换（ColorJitter）

```python
transforms.ColorJitter(
    brightness=0.2,  # 亮度 ±20%
    contrast=0.2,    # 对比度 ±20%
    saturation=0.2,  # 饱和度 ±20%
    hue=0.1          # 色调 ±10%
)
```

---

## 三、训练集 vs 测试集

```python
# 训练集：含随机增强
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(28),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

# 测试集：确定性变换
test_transform = transforms.Compose([
    transforms.Resize(28),
    transforms.CenterCrop(28),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
```

> **黄金原则：训练集用随机增强增加多样性，测试集用确定性变换保持原始分布。**

---

## 四、transforms.v2（PyTorch 2.0+）

新版支持直接对 Tensor 做几何变换，与 `torch.compile` 兼容。

```python
import torchvision.transforms.v2 as T

transform = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ToImage(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(mean=[0.485], std=[0.229])
])
```

---

## 五、关键要点

1. **顺序不能错**：`ToTensor()` 必须在 `Normalize()` 之前
2. **几何变换在 ToTensor 之前**：`RandomCrop` 等对 PIL.Image 操作
3. **训练集随机增强，测试集确定性**：这是最重要的原则
4. **自定义统计量**：非 ImageNet 数据应计算自己的 mean/std
5. **transforms.v2**：新版支持 Tensor 直接操作 + `torch.compile`

---

## 六、相关文件

- `transform_demo.py` — 变换操作演示
- `data_augmentation.py` — 训练集 vs 测试集 pipeline
- `compare_augmentation.py` — 有无增强的效果对比实验

---

## 七、CIFAR-10 迁移（Step 04 扩展）

将训练集从 MNIST 迁移到 CIFAR-10 是检验数据预处理知识的好方法。

### CIFAR-10 数据特点

| 特性 | MNIST | CIFAR-10 |
|------|-------|----------|
| 图像尺寸 | 28×28 | 32×32 |
| 通道数 | 1 (灰度) | 3 (RGB) |
| 类别数 | 10 | 10 |
| 训练集大小 | 60,000 | 50,000 |
| 测试集大小 | 10,000 | 10,000 |
| 复杂度 | 低（手写数字） | 中（真实场景物体） |

### CIFAR-10 标准化值

```python
# CIFAR-10 标准归一化值（从训练集统计）
transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
```

### CIFAR-10 数据加载示例

```python
from torchvision import datasets, transforms

# 训练集：含数据增强
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

# 测试集：仅标准化
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

train_set = datasets.CIFAR10('./data', train=True, download=True, transform=train_transform)
test_set = datasets.CIFAR10('./data', train=False, download=True, transform=test_transform)
```

### CNN 模型架构（CIFAR-10）

```python
class CIFAR10CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 10),
        )
```

### 数据增强 vs 无增强 对比实验

```bash
# 运行对比实验
cd step04 && python analyze_cifar10.py --epochs 20 --batch-size 128
```

预期结果：增强后的模型通常比无增强模型高 3-8% 的准确率。

### 相关文件

- `data_augmentation_cifar10.py` — CIFAR-10 数据加载 + CNN 模型
- `analyze_cifar10.py` — 增强 vs 无增强 benchmark
- `transforms.md` — 补充参考文档

---

## 数学视角：卷积是局部微分算子

![conv](../docs/figures/05-convolution-geometry.png)

- **原理**：卷积是局部加权和；Sobel 核近似 ∂/∂x、∂/∂y。
- **几何**：竖直边缘只对 ∂x 有强响应；幅值 `√(gx²+gy²)` 与边缘方向无关。
- **应用**：`Normalize` 是把像素分布平移缩放到零均值单位方差；数据增广是在群作用下保持标签不变。
- **边界**：CNN 学到的核未必可解释为边缘检测器，这里说明的是**线性算子**的几何意义。
