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
- `transforms.md` — 补充参考文档
