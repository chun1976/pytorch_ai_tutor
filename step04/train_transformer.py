# train_transformer.py
import torch
import argparse
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import VisionTransformer
from utils import Trainer, get_device
import matplotlib.pyplot as plt
import signal
import sys

# 优雅 Ctrl+C
def signal_handler(sig, frame):
    print('\nCtrl+C 捕获，正在保存 checkpoint...')
    trainer.save_checkpoint(epoch)
    sys.exit(0)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# 数据
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_loader = DataLoader(torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform),
                          batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
test_loader = DataLoader(torchvision.datasets.MNIST('./data', train=False, transform=transform),
                         batch_size=1000, shuffle=False, num_workers=4, pin_memory=True)

# 模型
model = VisionTransformer(patch_size=7, d_model=384, num_heads=8, num_layers=6)

# 参数
args = argparse.Namespace()
args.lr = 1e-3
args.epochs = 20

# 训练器
trainer = Trainer(model, train_loader, test_loader, args)

# 主循环
for epoch in range(trainer.start_epoch, args.epochs + 1):
    trainer.train_one_epoch(epoch)
    acc = trainer.test(epoch)
    trainer.save_checkpoint(epoch)
    if acc > trainer.best_acc:
        trainer.best_acc = acc
        trainer.save_checkpoint(epoch, is_best=True)
        print(f"New best: {acc:.2f}% → best.pt")

# 训练完自动可视化注意力
def visualize_attention():
    model.eval()
    model.to(get_device())
    num_layers = model.num_layers
    fig, axes = plt.subplots(4, num_layers, figsize=(4*num_layers, 16))
    with torch.no_grad():
        for idx, (imgs, label) in enumerate(test_loader):
            if idx >= 4: break
            img = imgs[:1].to(get_device())
            _, attn_list = model(img)
            for layer_idx, attn in enumerate(attn_list):
                attn_map = attn[0].mean(0).cpu().numpy()
                ax = axes[idx, layer_idx]
                im = ax.imshow(attn_map, cmap='viridis')
                ax.set_title(f'Layer {layer_idx+1} | Label: {label[0].item()}')
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046)
    plt.suptitle("ViT Attention Maps on MNIST", fontsize=20)
    plt.tight_layout()
    plt.show()

print("训练完成！正在弹出注意力热图...")
visualize_attention()