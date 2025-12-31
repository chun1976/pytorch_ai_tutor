# train_transformer.py
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import VisionTransformer
from utils import Trainer, get_device  # 直接复用你 Step 2 的 Trainer！

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_set = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
test_set  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=4, pin_memory=True)

model = VisionTransformer(patch_size=7, d_model=384, num_heads=8, num_layers=6)
# trainer = Trainer(model, train_loader, test_loader, args=None)  # 直接用你 Step 2 的 Trainer 类

# 直接跑！
import argparse
#parser = argparse.Namespace(lr=3e-4, epochs=15, batch_size=256)
#trainer.args = args

args = argparse.Namespace()
args.lr = 1e-3
args.epochs = 15
args.batch_size=256

trainer = Trainer(model,train_loader,test_loader,args)
trainer.best_acc = 0

for epoch in range(1, 16):
    trainer.train_one_epoch(epoch)
    acc = trainer.test(epoch)
    trainer.save_checkpoint(epoch)
    if acc > getattr(trainer, 'best_acc', 0):
        trainer.best_acc = acc
        trainer.save_checkpoint(epoch, is_best=True)
