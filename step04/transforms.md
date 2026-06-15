## 一、基本概念

### 1. `torchvision.transforms` 是什么？
- 是一个包含多种图像变换函数的模块。
- 每个变换是一个可调用对象（callable），可以作用于 `PIL.Image` 或 `torch.Tensor`。
- 多个变换可通过 `transforms.Compose()` 组合成一个流水线。

### 2. 典型使用场景
```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform)
```

> 注意：**顺序很重要**！例如必须先 `ToTensor()` 再 `Normalize()`，因为 `Normalize` 要求输入是 `Tensor` 且值在 `[0, 1]` 范围内。

---

## 二、核心预处理操作详解

### （1）裁剪（Cropping）

裁剪用于从原始图像中提取感兴趣区域，或统一输入尺寸。

#### 常见裁剪变换：

| 变换 | 说明 |
|------|------|
| `transforms.CenterCrop(size)` | 从图像中心裁剪出 `size × size`（或 `(h, w)`）的区域。若原图小于目标尺寸，会用 0 填充。 |
| `transforms.RandomCrop(size, padding=None)` | 随机位置裁剪。常用于数据增强。可加 padding 避免边界问题。 |
| `transforms.RandomResizedCrop(size, scale=(0.08, 1.0), ratio=(3/4, 4/3))` | 先随机裁剪一个区域（按比例缩放和宽高比），再 resize 到 `size`。广泛用于 ImageNet 预处理。 |

#### 示例：
```python
# 随机裁剪 224x224 区域，允许原图外扩 4 像素（padding）
transforms.RandomCrop(224, padding=4)

# 随机缩放裁剪（模拟多尺度）
transforms.RandomResizedCrop(224, scale=(0.8, 1.0))
```

> **作用**：  
> - 数据增强：增加模型对位置变化的鲁棒性。  
> - 尺寸标准化：使所有输入图像具有相同尺寸（如 224×224），适配 CNN 输入。

---

### （2）翻转（Flipping）

翻转是一种简单但有效的**数据增强**手段，提升模型泛化能力。

#### 常见翻转变换：

| 变换 | 说明 |
|------|------|
| `transforms.RandomHorizontalFlip(p=0.5)` | 以概率 `p`（默认 0.5）水平翻转图像。适用于左右对称物体（如人脸、汽车）。 |
| `transforms.RandomVerticalFlip(p=0.5)` | 垂直翻转。适用于上下对称场景（较少用，如卫星图）。 |
| `transforms.RandomRotation(degrees)` | 虽非翻转，但常与翻转配合使用，进行旋转增强。 |

#### 示例：
```python
transforms.RandomHorizontalFlip()  # 50% 概率左右翻转
```

> **注意**：测试/推理阶段通常**不使用随机翻转**，只保留确定性变换（如 `CenterCrop` + `ToTensor` + `Normalize`）。

---

### （3）归一化（Normalization）

将像素值从 `[0, 1]` 或 `[0, 255]` 映射到接近标准正态分布的范围，加速训练并提升稳定性。

#### 关键步骤：
1. **先转换为 Tensor**：`transforms.ToTensor()`  
   - 将 `PIL.Image`（H×W×C，值 0–255）转为 `torch.Tensor`（C×H×W，值 0.0–1.0）。
2. **再归一化**：`transforms.Normalize(mean, std)`  
   - 对每个通道独立进行：`output = (input - mean) / std`

#### 归一化公式（按通道）：
$$
x_{\text{norm}}^{(c)} = \frac{x^{(c)} - \mu_c}{\sigma_c}
$$

#### 常用均值与标准差（针对 ImageNet）：
```python
mean = [0.485, 0.456, 0.406]   # RGB 三通道均值
std  = [0.229, 0.224, 0.225]   # RGB 三通道标准差

normalize = transforms.Normalize(mean=mean, std=std)
```

> **为什么用 ImageNet 的统计量？**  
> 如果你使用在 ImageNet 上预训练的模型（如 ResNet），必须使用相同的归一化参数，否则特征分布不匹配，性能下降。

#### MNIST 示例（单通道灰度图）：
```python
transforms.Normalize((0.1307,), (0.3081,))  # MNIST 的全局均值和标准差
```

---

## 三、完整预处理管道示例

### 训练集（含数据增强）：
```python
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

### 验证/测试集（确定性变换）：
```python
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

> ✅ **最佳实践**：训练用随机增强，验证/测试用固定变换。

---

## 四、注意事项

1. **顺序不能错**：
   - `ToTensor()` 必须在 `Normalize()` 之前。
   - 几何变换（如 `RandomCrop`）应在 `ToTensor()` 之前（虽然新版 PyTorch 支持 Tensor 输入，但传统流程仍推荐 PIL → Tensor）。

2. **数据类型**：
   - 大多数变换接受 `PIL.Image`，但部分（如 `Normalize`）只接受 `Tensor`。

3. **自定义统计量**：
   - 若使用自定义数据集，应计算自己的 `mean` 和 `std`，而非盲目套用 ImageNet 的值。

4. **GPU 加速**：
   - 预处理在 CPU 上进行，是训练瓶颈之一。可使用 `torchvision.transforms.v2`（新版）或 `DALI` 等库加速。

---

## 五、扩展：`torchvision.transforms.v2`（PyTorch 2.0+）

新版 `transforms.v2` 支持：
- 直接对 `Tensor` 进行几何变换（无需转回 PIL）。
- 更好的批处理支持。
- 与 `torch.compile` 兼容。

示例：
```python
import torchvision.transforms.v2 as T

transform = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

---

## 总结

| 操作 | 目的 | 是否用于训练 | 是否用于测试 |
|------|------|---------------|---------------|
| 裁剪（Random/Center） | 尺寸统一 + 数据增强 | ✅（Random） | ✅（Center） |
| 翻转（Horizontal/Vertical） | 增强泛化能力 | ✅ | ❌（通常不用） |
| 归一化（Normalize） | 特征标准化，加速收敛 | ✅ | ✅（必须一致） |

通过合理组合这些变换，你可以构建高效、鲁棒的图像预处理管道，显著提升模型性能。

如需针对特定任务（如目标检测、分割）的预处理方案，也可进一步扩展（如使用 `transforms.RandomAffine`、`transforms.GaussianBlur` 等）。