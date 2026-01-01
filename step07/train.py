# train.py（完整修复版）
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import datetime
import math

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
        self.base_lr = args.lr
        self.warmup_epochs = 5  # 前5个epoch线性warmup
        self.start_epoch = 1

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
        # Warmup + Cosine Decay（总 epochs 用 args.epochs）
        total_epochs = self.args.epochs
        if epoch <= self.warmup_epochs:
            lr_scale = epoch / float(self.warmup_epochs)
            current_lr = self.base_lr * lr_scale
        else:
            # Cosine 衰减：从 base_lr 衰减到 base_lr * 0.01
            cosine_decay = 0.5 * (1 + math.cos(math.pi * (epoch - self.warmup_epochs) / (total_epochs - self.warmup_epochs)))
            current_lr = self.base_lr * (0.01 + 0.99 * cosine_decay)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_lr
        

        self.model.train()
        total_loss = 0
        total_aux_loss = 0

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(get_device()), target.to(get_device())

            self.optimizer.zero_grad()
            logits, _, aux_loss = self.model(data)
            ce_loss = self.criterion(logits, target)
            loss = ce_loss + aux_loss
            loss.backward()
            self.optimizer.step()

            total_loss += ce_loss.item()
            total_aux_loss += aux_loss.item()

            if batch_idx % 100 == 0:
                print(f"Train Epoch: {epoch} [{batch_idx*len(data)}/{len(self.train_loader.dataset)}] "
                      f"CE Loss: {ce_loss.item():.6f} Aux Loss: {aux_loss.item():.6f}")

        # 2. 计算平均值
        avg_loss = total_loss / len(self.train_loader)
        avg_aux = total_aux_loss / len(self.train_loader)

        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        self.writer.add_scalar("AuxLoss/train", avg_aux, epoch)

        # 3. 汇总打印（放在最后，确保 avg_loss 已计算）
        print(f"Epoch {epoch} | Avg Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")

        return avg_loss

    def test(self, epoch):
        self.model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(get_device()), target.to(get_device())
                logits, _, _ = self.model(data)
                pred = logits.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        acc = 100. * correct / len(self.test_loader.dataset)
        self.writer.add_scalar("Accuracy/test", acc, epoch)
        
        print(f"Epoch {epoch} | Test Acc: {acc:.2f}%")
        
        return acc