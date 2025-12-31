# utils.py
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import datetime
from torch.optim.lr_scheduler import CosineAnnealingLR

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Trainer:
    def __init__(self, model, train_loader, test_loader, args):
        self.model = model.to(get_device())
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.args = args
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        # 先创建 scheduler
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=args.epochs)

        self.start_epoch = 1
        self.best_acc = 0.0

        # TensorBoard
        log_dir = Path("logs") / "vit_mnist" / datetime.datetime.now().strftime("%m%d-%H%M")
        log_dir.parent.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        print(f"TensorBoard: tensorboard --logdir=logs/vit_mnist")

        # 自动加载最新 checkpoint
        ckpt_path = Path("checkpoints/latest.pt")
        if ckpt_path.exists():
            self.load_checkpoint(ckpt_path)

    def save_checkpoint(self, epoch, is_best=False):
        state = {
            'epoch': epoch,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'best_acc': self.best_acc,
        }
        Path("checkpoints").mkdir(exist_ok=True)
        torch.save(state, "checkpoints/latest.pt")
        if is_best:
            torch.save(state, "checkpoints/best.pt")
        print(f"Checkpoint 已保存 → epoch {epoch}")

    def load_checkpoint(self, path):
        state = torch.load(path, map_location='cpu')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        if 'scheduler' in state:
            self.scheduler.load_state_dict(state['scheduler'])
        else:
            print("旧版 checkpoint 未保存 scheduler，已重新初始化")
        self.best_acc = state.get('best_acc', 0.0)
        self.start_epoch = state.get('epoch', 0) + 1
        print(f"恢复训练 → 从 epoch {self.start_epoch} 继续，best_acc = {self.best_acc:.2f}%")

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        for i, (data, target) in enumerate(self.train_loader):
            data, target = data.to(get_device()), target.to(get_device())
            self.optimizer.zero_grad()
            logits, _ = self.model(data)
            loss = self.criterion(logits, target)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

            if i % 100 == 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(f"Train Epoch: {epoch} [{i*len(data)}/{len(self.train_loader.dataset)}] "
                      f"Loss: {loss.item():.6f} | LR: {lr:.6f}")

        avg_loss = total_loss / len(self.train_loader)
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        self.writer.add_scalar("LR", self.optimizer.param_groups[0]['lr'], epoch)
        self.scheduler.step()
        return avg_loss

    def test(self, epoch):
        self.model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(get_device()), target.to(get_device())
                logits, _ = self.model(data)
                pred = logits.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        acc = 100. * correct / len(self.test_loader.dataset)
        print(f"\nTest Accuracy: {correct}/{len(self.test_loader.dataset)} ({acc:.2f}%)  ← Epoch {epoch}\n")
        self.writer.add_scalar("Accuracy/test", acc, epoch)
        return acc