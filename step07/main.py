import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import VisionMoE  # 导入MoE模型
from train import Trainer, get_device  # 复用Trainer
import argparse

def main():
    # 参数入口：默认值 + 可调
    parser = argparse.ArgumentParser(description="Train VisionMoE on MNIST")
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate (default: 1e-3)')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs (default: 15)')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size (default: 256)')
    parser.add_argument('--num_experts', type=int, default=8, help='Number of experts in MoE (default: 8)')
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=4, pin_memory=True)

    model = VisionMoE(patch_size=7, d_model=384, num_heads=8, num_layers=6, num_experts=args.num_experts)

    print(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f"Model size on GPU: {torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 'N/A'} MB")

    trainer = Trainer(model, train_loader, test_loader, args)
    trainer.best_acc = 0

    for epoch in range(trainer.start_epoch, args.epochs + 1):
        avg_loss = trainer.train_one_epoch(epoch)
        acc = trainer.test(epoch)
        # 每轮输出：轮次、损失、学习率、准确率（在Trainer中已打印，这里汇总）
        trainer.save_checkpoint(epoch)
        if acc > trainer.best_acc:
            trainer.best_acc = acc
            trainer.save_checkpoint(epoch, is_best=True)

if __name__ == "__main__":
    main()