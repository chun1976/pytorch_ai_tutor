import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from model import VisionTransformer  # 更新后的model.py
from utils import Trainer  # Step 2的Trainer类（假设支持writer）

# 数据加载（MNIST）
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# 模型
model = VisionTransformer()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

# 损失和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)  # MoE用小lr

# Trainer（复用Step 2，假设已集成TensorBoard writer）
trainer = Trainer(model, optimizer, criterion, train_loader, test_loader, device=device, epochs=5, log_dir='logs_moe')

# 更新Trainer的train_epoch（需在utils.py中修改，或在这里覆盖）
def custom_train_epoch(self, epoch):
    self.model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(self.train_loader):
        data, target = data.to(self.device), target.to(self.device)
        self.optimizer.zero_grad()
        outputs, _, aux_loss = self.model(data, writer=self.writer, global_step=epoch * len(self.train_loader) + batch_idx)  # 获取aux_loss
        ce_loss = self.criterion(outputs, target)
        loss = ce_loss + aux_loss  # 加aux_loss
        loss.backward()
        self.optimizer.step()
        total_loss += loss.item()
        
        if self.writer:
            self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.writer.add_scalar('train/ce_loss', ce_loss.item(), self.global_step)
            self.writer.add_scalar('train/aux_loss', aux_loss.item(), self.global_step)
        self.global_step += 1
    
    avg_loss = total_loss / len(self.train_loader)
    print(f'Epoch [{epoch}] Train Loss: {avg_loss:.4f}')
    return avg_loss

# 假设Trainer有train_epoch方法，覆盖它（或在utils.py中更新）
trainer.train_epoch = custom_train_epoch.__get__(trainer)  # 绑定到实例

# 训练
trainer.train()

# Checkpoint保存/恢复已由Trainer支持（save_checkpoint/load_checkpoint）