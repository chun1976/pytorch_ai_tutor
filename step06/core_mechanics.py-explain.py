#!/usr/bin/env python3
"""
Step 06：PyTorch 核心机制详解（教学注释版）
============================================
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

    '''
    1. Autograd 是什么？
       Autograd 是 PyTorch 的自动微分引擎。它记录了所有涉及 requires_grad=True 的张量
       的操作，构建了一个有向无环图（DAG，Directed Acyclic Graph），称为"计算图"。
       当调用 .backward() 时，Autograd 沿计算图反向传播，自动计算每个参数的梯度。
       
       手动微分 vs 自动微分：
       - 手动微分：容易出错、耗时、难以维护
       - 数值微分：精度低、计算量大（每个参数需要一次前向传播）
       - 自动微分：精确、高效、易用（PyTorch/TensorFlow/JAX 都使用）
    '''

    # 1.1 基本张量操作与梯度追踪
    '''
    2. requires_grad=True
       设置 requires_grad=True 告诉 PyTorch 追踪这个张量上的所有操作。
       只有 requires_grad=True 的张量才有 .grad 属性。
    '''
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x ** 2 + 2 * x + 1  # (x+1)^2
    y.sum().backward()

    print("\n1.1 基本梯度计算:")
    print(f"  x = {x.tolist()}")
    print(f"  y = x^2 + 2x + 1")
    '''
    3. 验证梯度
       dy/dx = 2x + 2
       x=[1,2,3] -> dy/dx = [4, 6, 8]
    '''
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
    '''
    4. 链式法则
       dd/da = dc/da + da/da + db/da = b + 1 + 0 = 3 + 1 = 4
       dd/db = dc/db + da/db + db/db = a + 0 + 1 = 2 + 1 = 3
    '''
    print(f"  dd/da = 1 + b = {a.grad.item()}")
    print(f"  dd/db = c + a = {b.grad.item()}")

    # 1.3 梯度累积
    print("\n1.3 梯度累积:")
    w = torch.tensor([1.0], requires_grad=True)
    for i in range(3):
        loss = (w - 0.5) ** 2
        '''
        5. retain_graph=True
           默认情况下，backward() 会释放计算图以节省内存。
           如果需要多次反向传播（如 RNN 的 BPTT），需要 retain_graph=True。
        '''
        loss.backward(retain_graph=True)
        print(f"  iter {i+1}: grad = {w.grad.item():.4f}")
    print(f"  累积梯度 = {w.grad.item():.4f}")
    '''
    6. 梯度清零
       w.grad.zero_() 清零梯度。
       这是每个训练 batch 开始前的必要步骤。
    '''
    w.grad.zero_()

    # 1.4 关闭梯度追踪（推理模式）
    print("\n1.4 梯度追踪控制:")
    x = torch.randn(3, requires_grad=True)
    '''
    7. detach()
       detach() 创建一个与新张量共享数据但不需要梯度的副本。
       常用于：
       - 从计算图中分离中间结果
       - 在推理时节省内存
    '''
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

    '''
    8. register_forward_hook
       Hook 函数接收三个参数：
       - module：当前模块
       - input：模块的输入
       - output：模块的输出
       
       Hook 的用途：
       - 调试：查看中间层的输出
       - 可视化：提取特征图
       - 正则化：对特定层的输出施加约束
    '''
    hook_handles = []

    def forward_hook(module, input, output):
        print(f"  [Forward Hook] 输入形状: {input[0].shape}, 输出形状: {output.shape}")

    handle = model.fc1.register_forward_hook(forward_hook)
    hook_handles.append(handle)

    x = torch.randn(2, 10)
    _ = model(x)

    # 2.2 后向 Hook
    print("\n2.2 后向 Hook（捕获梯度）:")

    '''
    9. register_backward_hook
       Hook 函数接收两个参数：
       - grad_input：输入的梯度
       - grad_output：输出的梯度
       
       用途：
       - 梯度监控：检测梯度消失/爆炸
       - 梯度裁剪：限制梯度范数
       - 梯度分析：研究不同层的梯度分布
    '''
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

    '''
    10. 梯度消失和梯度爆炸
        梯度消失：深层网络中，梯度逐层相乘趋近于 0，导致底层参数几乎不更新。
        梯度爆炸：深层网络中，梯度逐层相乘变得极大，导致参数更新不稳定。
        
        解决方案：
        - 梯度裁剪（clip_grad_norm_）
        - 残差连接（ResNet）
        - 适当的初始化（He/Xavier）
        - BatchNorm / LayerNorm
    '''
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

    '''
    11. 调度器特点总结
        StepLR         : 固定步长衰减，简单直接
        MultiStepLR    : 自定义衰减时间点，灵活可控
        ExponentialLR  : 指数衰减，平滑下降
        CosineAnnealing: 余弦退火，先快后慢，适合精细调优
        ReduceLROnPlateau: 基于验证集性能自适应调整
    '''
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
