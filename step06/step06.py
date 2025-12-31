# ==================== Step 6 - OOP 版本（Colab + T4 GPU 友好） ====================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import math
from dataclasses import dataclass
from typing import Tuple, List, Optional

# ------------------- 1. 配置类（集中管理超参数） -------------------
@dataclass
class Config:
    batch_size: int = 256
    test_batch_size: int = 1000
    epochs: int = 5
    lr: float = 1e-3
    patch_size: int = 7
    d_model: int = 384
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def print_info(self):
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size} | Epochs: {self.epochs} | LR: {self.lr}")


# ------------------- 2. 数据管理器（职责：数据加载与变换） -------------------
class MNISTDataManager:
    def __init__(self, config: Config):
        self.config = config
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def get_loaders(self) -> Tuple[DataLoader, DataLoader]:
        train_set = torchvision.datasets.MNIST(
            './data', train=True, download=True, transform=self.transform
        )
        test_set = torchvision.datasets.MNIST(
            './data', train=False, download=True, transform=self.transform
        )

        train_loader = DataLoader(
            train_set,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.config.test_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        return train_loader, test_loader


# ------------------- 3. Vision Transformer 模型（完整 OOP 实现） -------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        
        Q = self.q_linear(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        K = self.k_linear(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        V = self.v_linear(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        
        context = context.transpose(1, 2).contiguous().view(B, N, -1)
        return self.out_linear(context), attn


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, attn_weights


class VisionTransformer(nn.Module):
    def __init__(self, patch_size: int, d_model: int, num_heads: int, 
                 num_layers: int, num_classes: int = 10, dropout: float = 0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model))
        
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout) 
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # Patch + Position Embedding
        x = self.patch_embed(x)                     # (B, d, 4, 4)
        x = x.flatten(2).transpose(1, 2)            # (B, 16, d)
        x = x + self.pos_embed
        
        attn_weights_list = []
        for block in self.blocks:
            x, attn = block(x)
            attn_weights_list.append(attn)
            
        x = self.norm(x.mean(dim=1))  # Global average pooling
        logits = self.head(x)
        return logits, attn_weights_list


# ------------------- 4. 训练控制器（Trainer） -------------------
class ViTTrainer:
    def __init__(self, model: nn.Module, train_loader: DataLoader, 
                 test_loader: DataLoader, config: Config):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.lr)
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    def train_one_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        for data, target in self.train_loader:
            data, target = data.to(self.config.device), target.to(self.config.device)
            
            self.optimizer.zero_grad()
            logits, _ = self.model(data)
            loss = self.criterion(logits, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(self.train_loader)
        print(f"Epoch [{epoch}/{self.config.epochs}] - Loss: {avg_loss:.4f}")
        return avg_loss

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        correct = 0
        total = 0
        for data, target in self.test_loader:
            data, target = data.to(self.config.device), target.to(self.config.device)
            logits, _ = self.model(data)
            pred = logits.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
            
        acc = 100. * correct / total
        print(f"Test Accuracy: {acc:.2f}%")
        return acc

    def run(self):
        for epoch in range(1, self.config.epochs + 1):
            self.train_one_epoch(epoch)
            self.evaluate()


# ------------------- 5. 主程序（依赖注入风格） -------------------
def main():
    config = Config()
    config.print_info()

    data_manager = MNISTDataManager(config)
    train_loader, test_loader = data_manager.get_loaders()

    model = VisionTransformer(
        patch_size=config.patch_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout
    )

    trainer = ViTTrainer(model, train_loader, test_loader, config)
    trainer.run()

    print("\nStep 6 OOP 版本完成！")
    print("你已经完成了：")
    print("• Tensor 操作理解")
    print("• Autograd 机制掌握")
    print("• 模块化、职责清晰的 ViT 训练框架")


if __name__ == "__main__":
    main()