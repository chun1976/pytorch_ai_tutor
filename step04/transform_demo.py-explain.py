#!/usr/bin/env python3
"""
Step 04 - torchvision.transforms 演示（教学注释版）
====================================================
演示常用的图像变换操作：ToTensor, Normalize, RandomCrop,
RandomHorizontalFlip, RandomRotation, ColorJitter, Resize, CenterCrop。

用法：
    python transform_demo.py [--show]

注意：MNIST 是灰度图（单通道），部分变换（如 ColorJitter）需要三通道。
"""
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


def demo_to_tensor_and_normalize():
    """演示 ToTensor + Normalize 的顺序和效果。"""
    print("=" * 60)
    print("1. ToTensor + Normalize 演示")
    print("=" * 60)

    # 创建一张随机灰度图（模拟 MNIST 风格）
    fake_img = Image.fromarray(np.random.randint(0, 256, (28, 28), dtype=np.uint8), mode="L")

    # 只转 Tensor（不归一化）
    to_tensor = transforms.ToTensor()
    tensor_only = to_tensor(fake_img)
    print(f"  ToTensor 后: min={tensor_only.min():.4f}, max={tensor_only.max():.4f}")

    '''
    1. ToTensor + Normalize 的关键点
       - ToTensor 将 PIL 图像 (0-255 uint8) 转为 Tensor (0.0-1.0 float)
       - Normalize 对 Tensor 做 Z-Score 标准化: (x - mean) / std
       - 顺序很重要：必须先 ToTensor 再 Normalize！
         因为 Normalize 操作的是 Tensor，不是 PIL 图像
    '''
    # ToTensor + Normalize（MNIST 的均值和标准差）
    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    normalized = normalize(fake_img)
    print(f"  Normalize 后: min={normalized.min():.4f}, max={normalized.max():.4f}")
    print(f"  Normalize 后: mean={normalized.mean():.4f}, std={normalized.std():.4f}")
    print()


def demo_geometric_transforms():
    """演示几何变换：裁剪、翻转、旋转。"""
    print("=" * 60)
    print("2. 几何变换演示")
    print("=" * 60)

    # 创建一张 56x56 的随机图（模拟更高分辨率）
    fake_img = Image.fromarray(np.random.randint(0, 256, (56, 56), dtype=np.uint8), mode="L")

    '''
    2. 几何变换列表
       - CenterCrop：从中心裁剪，确定性操作
       - RandomCrop：随机位置裁剪，增强多样性
       - RandomResizedCrop：随机大小和比例的裁剪
       - RandomHorizontalFlip：水平翻转
       - RandomVerticalFlip：垂直翻转
       - RandomRotation：随机旋转
       
       所有几何变换都在 PIL 图像上操作，必须在 ToTensor 之前！
    '''
    transforms_list = [
        ("CenterCrop(28)", transforms.CenterCrop(28)),
        ("RandomCrop(28, padding=4)", transforms.RandomCrop(28, padding=4)),
        ("RandomResizedCrop(28, scale=(0.8, 1.0))", transforms.RandomResizedCrop(28, scale=(0.8, 1.0))),
        ("RandomHorizontalFlip(p=0.5)", transforms.RandomHorizontalFlip(p=0.5)),
        ("RandomVerticalFlip(p=0.5)", transforms.RandomVerticalFlip(p=0.5)),
        ("RandomRotation(15)", transforms.RandomRotation(15)),
    ]

    for name, t in transforms_list:
        result = t(fake_img)
        print(f"  {name:40s} -> {result.size}")

    print()


def demo_color_transforms():
    """演示颜色变换（需要 RGB 图）。"""
    print("=" * 60)
    print("3. 颜色变换演示（RGB 图）")
    print("=" * 60)

    # 创建一张随机 RGB 图
    fake_rgb = Image.fromarray(np.random.randint(0, 256, (28, 28, 3), dtype=np.uint8), mode="RGB")

    '''
    4. 颜色变换
       - ColorJitter：随机调整亮度、对比度、饱和度、色调
       - Grayscale：将 RGB 转为灰度图
       
       注意：MNIST 是灰度图，颜色变换不适用。
       颜色变换主要用于 CIFAR-10、ImageNet 等彩色数据集。
    '''
    transforms_list = [
        ("ColorJitter(brightness=0.2, contrast=0.2)",
         transforms.ColorJitter(brightness=0.2, contrast=0.2)),
        ("ColorJitter(hue=0.1)",
         transforms.ColorJitter(hue=0.1)),
        ("Grayscale(num_output_channels=1)",
         transforms.Grayscale(num_output_channels=1)),
    ]

    for name, t in transforms_list:
        result = t(fake_rgb)
        if isinstance(result, list):
            print(f"  {name:45s} -> list of {len(result)} tensors")
        else:
            print(f"  {name:45s} -> {result.size}")

    print()


def demo_pipeline():
    """演示训练集和测试集的不同 transform pipeline。"""
    print("=" * 60)
    print("4. 训练集 vs 测试集 Pipeline 对比")
    print("=" * 60)

    # 训练集：含数据增强
    '''
    5. 训练集 Pipeline
       使用随机增强，每次加载数据时都会产生不同的结果。
       这相当于无限扩充了训练数据集。
    '''
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(28, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # 测试集：确定性变换
    '''
    6. 测试集 Pipeline
       使用确定性变换，保证每次评估结果一致。
       测试集不需要数据增强。
    '''
    test_transform = transforms.Compose([
        transforms.Resize(28),
        transforms.CenterCrop(28),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    print("  训练集 transform:")
    for i, t in enumerate(train_transform.transforms, 1):
        print(f"    {i}. {t}")
    print()
    print("  测试集 transform:")
    for i, t in enumerate(test_transform.transforms, 1):
        print(f"    {i}. {t}")
    print()


def demo_v2_api():
    """演示 torchvision.transforms.v2（PyTorch 2.0+）。"""
    print("=" * 60)
    print("5. transforms.v2 API 演示（PyTorch 2.0+）")
    print("=" * 60)

    try:
        import torchvision.transforms.v2 as T

        '''
        7. transforms.v2 的优势
           - 支持直接在 Tensor 上做几何变换（不需要先转 PIL）
           - 支持 torch.compile（编译加速）
           - 更好的批处理支持（batched transforms）
           - 统一的 API：PIL 图像和 Tensor 都支持
           
           例如：ToImage() 和 ToDtype() 替代了 ToTensor()
        '''
        transform_v2 = T.Compose([
            T.RandomResizedCrop(28, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=[0.1307], std=[0.3081]),
        ])

        # 创建随机 Tensor 测试
        fake_tensor = torch.rand(3, 28, 28)
        result = transform_v2(fake_tensor)
        print(f"  v2 处理 Tensor: {fake_tensor.shape} -> {result.shape}")
        print(f"  v2 处理后: mean={result.mean():.4f}, std={result.std():.4f}")
        print("  （v2 支持 torch.compile 和更好的批处理）")
    except ImportError:
        print("  torchvision.transforms.v2 不可用（需要 torchvision >= 0.15）")
    print()


def main():
    print("\nStep 04: torchvision.transforms 演示\n")

    demo_to_tensor_and_normalize()
    demo_geometric_transforms()
    demo_color_transforms()
    demo_pipeline()
    demo_v2_api()

    print("=" * 60)
    print("演示完成！")
    print("=" * 60)
    '''
    8. 关键要点总结
       1. ToTensor 必须在 Normalize 之前
       2. 训练集用随机增强，测试集用确定性变换
       3. 几何变换（RandomCrop）通常在 ToTensor 之前
       4. transforms.v2 支持 Tensor 直接操作 + torch.compile
    '''
    print("\n关键要点：")
    print("  1. ToTensor 必须在 Normalize 之前")
    print("  2. 训练集用随机增强，测试集用确定性变换")
    print("  3. 几何变换（RandomCrop）通常在 ToTensor 之前")
    print("  4. transforms.v2 支持 Tensor 直接操作 + torch.compile")


if __name__ == "__main__":
    main()
