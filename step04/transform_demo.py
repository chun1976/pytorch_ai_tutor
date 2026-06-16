#!/usr/bin/env python3
"""
Step 04 - torchvision.transforms 演示
======================================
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
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(28, scale=(0.8, 1.0)),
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

        # v2 支持直接在 Tensor 上做几何变换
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
    print("\n关键要点：")
    print("  1. ToTensor 必须在 Normalize 之前")
    print("  2. 训练集用随机增强，测试集用确定性变换")
    print("  3. 几何变换（RandomCrop）通常在 ToTensor 之前")
    print("  4. transforms.v2 支持 Tensor 直接操作 + torch.compile")


if __name__ == "__main__":
    main()
