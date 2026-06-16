#!/usr/bin/env python3
"""
Step 06：PyTorch 核心机制详解
==============================
涵盖三个核心主题：
1. Autograd 自动微分机制
2. Hook 钩子函数（前向/后向）
3. 学习率调度器对比

用法：
    python step06/core_mechanics.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable


# ============================================================
# 第一部分：Autograd 自动微分
# ============================================================

def demo_autograd():
    """演示 PyTorch 自动微分机制。"""
    print("=" * 60)
    print("第一部分：Autograd 自动微分")
    print("=" * 60)

    # 1.1 基本张量操作与梯度追踪
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x ** 2 + 2 * x + 1  # (x+1)^2
    y.sum().backward()

    print("\n1.1 基本梯度计算:")
    print(f"  x = {x.tolist()}")
    print(f"  y = x^2 + 2x + 1")
    print(f"  dy/dx = 2x + 2 = {x.grad.tolist()}")

    # 1.2 计算图可视化
    print("\n1.2 计算图示例:")
    a = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(3.0, requires_grad=True)
    c = a * b          # 6
    d = c + a + b      # 11
    d.backward()

    print(f"  a={a.item()}, b={b.item()}")
    print(f"  c = a * b = {c.item()}")
    print(f"  d = c + a + b = {d.item()}")
    print(f"  dd/da = 1 + b = {a.grad.item()}")
    print(f"  dd/db = c + a = {b.grad.item()}")

    # 1.3 梯度累积
    print("\n1.3 梯度累积:")
    w = torch.tensor([1.0], requires_grad=True)
    for i in range(3):
        loss = (w - 0.5) ** 2
        loss.backward(retain_graph=True)
        print(f"  iter {i+1}: grad = {w.grad.item():.4f}")
    print(f"  累积梯度 = {w.grad.item():.4f}")
    w.grad.zero_()

    # 1.4 关闭梯度追踪（推理模式）
    print("\n1.4 梯度追踪控制:")
    x = torch.randn(3, requires_grad=True)
    y_no_grad = x.detach().sum()
    z = (x ** 2).sum()
    print(f"  detach 后的张量 requires_grad: {y_no_grad.requires_grad}")
    print(f"  原始张量 requires_grad: {z.requires_grad}")

    print("\n✅ Autograd 演示完成\n")


# ============================================================
# 第二部分：Hook 钩子函数
# ============================================================

def demo_hooks():
    """演示 PyTorch Hook 机制。"""
    print("=" * 60)
    print("第二部分：Hook 钩子函数")
    print("=" * 60)

    # 2.1 前向 Hook
    print("\n2.1 前向 Hook（捕获中间输出）:")

    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 20)
            self.fc2 = nn.Linear(20, 5)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            return self.fc2(x)

    model = SimpleNet()
    hook_handles = []

    # 注册前向 hook
    def forward_hook(module, input, output):
        print(f"  [Forward Hook] 输入形状: {input[0].shape}, 输出形状: {output.shape}")

    handle = model.fc1.register_forward_hook(forward_hook)
    hook_handles.append(handle)

    x = torch.randn(2, 10)
    _ = model(x)

    # 2.2 后向 Hook
    print("\n2.2 后向 Hook（捕获梯度）:")

    def backward_hook(module, grad_input, grad_output):
        grad_norm = grad_output[0].norm().item()
        print(f"  [Backward Hook] {module.__class__.__name__} 梯度范数: {grad_norm:.4f}")

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handle = module.register_backward_hook(backward_hook)
            hook_handles.append(handle)

    loss = model(x).sum()
    loss.backward()

    # 2.3 梯度监控：检测消失/爆炸
    print("\n2.3 梯度监控（检测消失/爆炸）:")

    def gradient_monitor(module, grad_in, grad_out):
        if grad_out[0] is not None:
            norm = grad_out[0].norm().item()
            if norm < 1e-7:
                print(f"  ⚠️  警告: {module.__class__.__name__} 梯度可能消失!")
            elif norm > 1e3:
                print(f"  ⚠️  警告: {module.__class__.__name__} 梯度可能爆炸!")

    monitor_handle = model.fc1.register_backward_hook(gradient_monitor)
    hook_handles.append(monitor_handle)

    # 2.4 清理
    for h in hook_handles:
        h.remove()

    print("\n✅ Hook 演示完成\n")


# ============================================================
# 第三部分：学习率调度器
# ============================================================

def demo_lr_schedulers():
    """对比不同学习率调度器的效果。"""
    print("=" * 60)
    print("第三部分：学习率调度器对比")
    print("=" * 60)

    # 模拟训练过程
    epochs = 50
    schedulers = {
        "StepLR": optim.lr_scheduler.StepLR(
            optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0),
            step_size=10, gamma=0.5
        ),
        "MultiStepLR": optim.lr_scheduler.MultiStepLR(
            optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0),
            milestones=[15, 30, 45], gamma=0.5
        ),
        "ExponentialLR": optim.lr_scheduler.ExponentialLR(
            optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0),
            gamma=0.95
        ),
        "CosineAnnealingLR": optim.lr_scheduler.CosineAnnealingLR(
            optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0),
            T_max=epochs
        ),
        "ReduceLROnPlateau": optim.lr_scheduler.ReduceLROnPlateau(
            optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0),
            mode="min", factor=0.5, patience=5
        ),
    }

    print(f"\n{'Epoch':>5} | {'StepLR':>8} | {'MultiStep':>8} | {'ExpLR':>8} | {'Cosine':>8}")
    print("-" * 65)

    for epoch in range(1, epochs + 1):
        lr_values = {}
        for name, scheduler in schedulers.items():
            if name != "ReduceLROnPlateau":
                scheduler.step()
                lr_values[name] = scheduler.get_last_lr()[0]

        if epoch <= 50:
            print(f"{epoch:>5} | {lr_values['StepLR']:>8.4f} | {lr_values['MultiStep']:>8.4f} | "
                  f"{lr_values['ExponentialLR']:>8.4f} | {lr_values['CosineAnnealingLR']:>8.4f}")

    # 总结
    print("\n调度器特点对比:")
    print("""
  StepLR         : 固定步长衰减，简单直接
  MultiStepLR    : 自定义衰减时间点，灵活可控
  ExponentialLR  : 指数衰减，平滑下降
  CosineAnnealing: 余弦退火，先快后慢，适合精细调优
  ReduceLROnPlateau: 基于验证集性能自适应调整
""")

    print("✅ 调度器演示完成\n")


# ============================================================
# 第四部分：实战——带 Hook 和调度器的完整训练
# ============================================================

def demo_practical():
    """综合演示：Hook + 调度器 + 训练。"""
    print("=" * 60)
    print("第四部分：实战综合演示")
    print("=" * 60)

    # 创建简单模型
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

    # 注册梯度监控
    grad_history = []

    def monitor_grad(module, grad_in, grad_out):
        if grad_out[0] is not None:
            grad_history.append(grad_out[0].norm().item())

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module.register_backward_hook(monitor_grad)

    # 优化器和调度器
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    # 模拟训练
    print("\n模拟训练 20 轮:")
    for epoch in range(1, 21):
        # 随机模拟损失
        fake_loss = torch.randn(1) * 0.1 + 1.0
        fake_loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

        if epoch % 5 == 0:
            lr = scheduler.get_last_lr()[0]
            avg_grad = sum(grad_history[-10:]) / 10 if grad_history else 0
            print(f"  Epoch {epoch:2d} | LR: {lr:.4f} | Avg Grad Norm: {avg_grad:.4f}")

    print("\n✅ 实战综合演示完成\n")


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("\n🔧 PyTorch 核心机制详解\n")

    demo_autograd()
    demo_hooks()
    demo_lr_schedulers()
    demo_practical()

    print("=" * 60)
    print("🎉 全部演示完成！")
    print("=" * 60)
    print("\n已掌握的核心机制:")
    print("  1. Autograd 自动微分")
    print("  2. Hook 钩子函数")
    print("  3. 学习率调度器")
    print("  4. 梯度监控与调试")
