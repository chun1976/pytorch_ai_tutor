# utils.py
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import datetime

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Trainer:
    def __init__(self, model, train_loader, test_loader, args=None):
        self.model = model.to(get_device())
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.args = args
        self.criterion = torch.nn.CrossEntropyLoss()
        lr = args.lr if args else 1e-3
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.start_epoch = 1
        self.best_acc = 0

        # TensorBoard
        log_dir = Path("logs") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.writer = SummaryWriter(log_dir)
        print(f"TensorBoard: tensorboard --logdir={log_dir.parent}")

        # 自动加载最新 checkpoint
        ckpt_path = Path("checkpoints") / "latest.pt"
        if ckpt_path.exists():
            self.load_checkpoint(ckpt_path)

    def save_checkpoint(self, epoch, is_best=False):
        state = {
            'epoch': epoch,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        latest_path = Path("checkpoints/latest.pt")
        latest_path.parent.mkdir(exist_ok=True)
        torch.save(state, latest_path)
        if is_best:
            torch.save(state, Path("checkpoints/best.pt"))

    def load_checkpoint(self, path):
        state = torch.load(path)
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.start_epoch = state['epoch'] + 1
        print(f"Loaded checkpoint from epoch {state['epoch']}")

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(get_device()), target.to(get_device())

            self.optimizer.zero_grad()
            logits, _ = self.model(data)
            output = logits
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            if batch_idx % 100 == 0:
                print(f"Train Epoch: {epoch} [{batch_idx*len(data)}/{len(self.train_loader.dataset)}] Loss: {loss.item():.6f}")

        avg_loss = total_loss / len(self.train_loader)
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        return avg_loss

    def test(self, epoch):
        self.model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(get_device()), target.to(get_device())
                output,_ =  self.model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        acc = 100. * correct / len(self.test_loader.dataset)
        print(f"\nTest Accuracy: {correct}/{len(self.test_loader.dataset)} ({acc:.2f}%)\n")
        self.writer.add_scalar("Accuracy/test", acc, epoch)
        return acc

    def run(self, epochs=None):
        """完整训练流程。"""
        n_epochs = epochs or (self.args.epochs if self.args else 15)
        for epoch in range(1, n_epochs + 1):
            avg_loss = self.train_one_epoch(epoch)
            acc = self.test(epoch)
            self.save_checkpoint(epoch)
            if acc > self.best_acc:
                self.best_acc = acc
                self.save_checkpoint(epoch, is_best=True)
        print(f"\n训练完成！最佳测试准确率: {self.best_acc:.2f}%")
