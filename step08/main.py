# main.py
# MoE-enhanced Vision Transformer 训练入口（带丰富命令行参数）
# 使用示例：
#   python main.py --epochs 10 --lr 1e-4 --batch-size 128 --moe-experts 8 --moe-topk 2
#   python main.py --help 查看所有参数

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torch.utils.tensorboard import SummaryWriter
import os

# 假设你的文件结构如下：
# ├── main.py
# ├── model.py          # VisionTransformer 类（含MoE）
# ├── moe.py            # MoELayer, Expert, SimpleRouter
# └── utils.py          # Trainer 类（可选，如果不用Trainer可直接写循环）

# 如果你使用之前的 Trainer 类，请导入；这里提供两种方式：带Trainer / 纯手动循环
# 这里默认使用**纯手动循环**，更直观，易修改
from model import VisionTransformer   # 确保 model.py 已更新为含 MoE 的版本


def get_args():
    parser = argparse.ArgumentParser(description="MoE-ViT Training on MNIST")
    
    # 训练基本参数
    parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=128, help='批大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='初始学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='权重衰减')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    # 模型结构参数
    parser.add_argument('--d-model', type=int, default=384, help='模型维度')
    parser.add_argument('--num-heads', type=int, default=8, help='注意力头数')
    parser.add_argument('--num-layers', type=int, default=6, help='Transformer层数')
    parser.add_argument('--patch-size', type=int, default=7, help='ViT patch 大小')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout比例')
    
    # MoE 专用参数（关键可调项）
    parser.add_argument('--use-moe', action='store_true', default=True, help='是否使用MoE替换FFN')
    parser.add_argument('--moe-experts', type=int, default=8, help='MoE专家数量')
    parser.add_argument('--moe-topk', type=int, default=2, help='每个token激活的专家数（Top-K）')
    parser.add_argument('--moe-aux-weight', type=float, default=0.01, help='负载均衡辅助损失权重')
    
    # 工程化参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--log-dir', type=str, default='runs/moe_vit_mnist', help='TensorBoard日志目录')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints', help='模型保存目录')
    parser.add_argument('--save-every', type=int, default=5, help='每多少epoch保存一次checkpoint')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的checkpoint路径')
    
    return parser.parse_args()


def main():
    args = get_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # 随机种子
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    
    print(f"Starting training with config:")
    print(f"  Device       : {args.device}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  MoE enabled  : {args.use_moe}")
    if args.use_moe:
        print(f"  Experts      : {args.moe_experts}, Top-K: {args.moe_topk}, Aux weight: {args.moe_aux_weight}")
    
    # 数据准备
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    
    # 模型
    model = VisionTransformer(
        img_size=28,
        patch_size=args.patch_size,
        in_channels=1,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_classes=10,
        dropout=args.dropout
    )
    
    # 如果启用MoE，需要把MoE参数传进去（这里假设model.py支持在初始化时传入MoE配置）
    # 如果你的model.py不支持，可在创建后动态替换ffn层（较复杂，建议直接修改model.py）
    if args.use_moe:
        print("MoE mode activated.")
        # 假设 VisionTransformer 支持传入 moe 配置；否则需手动替换各层的ffn
        # 这里简化，假定 model.py 已修改为在 __init__ 中根据全局参数或参数对象创建 MoELayer
    
    model = model.to(args.device)
    
    # 优化器 & 损失
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    # TensorBoard
    writer = SummaryWriter(log_dir=args.log_dir)
    
    # 学习率调度（可选，可自行关闭或替换）
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # 恢复训练（可选）
    start_epoch = 0
    best_acc = 0.0
    if args.resume and torch.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        print(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.4f}")
    
    # 训练循环
    global_step = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(args.device), target.to(args.device)
            optimizer.zero_grad()
            
            # 前向 + aux_loss
            if args.use_moe:
                outputs, _, aux_loss = model(data, writer=writer, global_step=global_step)
                ce_loss = criterion(outputs, target)
                loss = ce_loss + aux_loss
            else:
                outputs, _, _ = model(data)  # 无MoE版本
                loss = criterion(outputs, target)
                aux_loss = torch.tensor(0.0, device=args.device)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # TensorBoard 记录
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/ce_loss', ce_loss.item(), global_step)
            writer.add_scalar('train/aux_loss', aux_loss.item(), global_step)
            writer.add_scalar('train/acc', 100.*correct/total, global_step)
            global_step += 1
        
        avg_loss = total_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # 验证
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(args.device), target.to(args.device)
                outputs, _, _ = model(data)
                _, predicted = outputs.max(1)
                test_total += target.size(0)
                test_correct += predicted.eq(target).sum().item()
        
        test_acc = 100. * test_correct / test_total
        
        print(f"Epoch [{epoch+1}/{args.epochs}] "
              f"Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Test Acc: {test_acc:.2f}%")
        
        writer.add_scalar('val/acc', test_acc, epoch)
        
        # 保存最佳模型 & 定期checkpoint
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_acc': best_acc
            }, f"{args.checkpoint_dir}/best_model.pth")
            print(f"  → Best model saved! Acc = {best_acc:.2f}%")
        
        if (epoch + 1) % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_acc': best_acc
            }, f"{args.checkpoint_dir}/checkpoint_epoch_{epoch+1}.pth")
        
        scheduler.step()
    
    writer.close()
    print("Training finished.")


if __name__ == '__main__':
    main()