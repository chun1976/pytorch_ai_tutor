# utils.py（教学注释版）
# Training utilities with TensorBoard logging and checkpoint management.
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


'''
1. get_device()
   简单的设备选择函数。优先使用 CUDA（GPU），如果没有则使用 CPU。
   在训练脚本中，建议统一使用这个函数来获取设备，避免硬编码。
'''
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


'''
2. Trainer 类
   这是整个训练框架的核心。它将训练循环、评估、日志记录和检查点管理
   封装在一个类中，使得训练脚本变得非常简洁。
   
   设计原则：
   - 单一职责：Trainer 只负责训练循环，不负责模型定义
   - 可复用：同一个 Trainer 可以用于不同的模型和数据集
   - 可扩展：可以轻松添加新的功能（如早停、学习率调度等）
'''
class Trainer:
    """Training loop with TensorBoard logging and checkpoint management."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        args: Any | None = None,
    ) -> None:
        '''
        3. 初始化 Trainer
           - model：要训练的 PyTorch 模型
           - train_loader：训练数据加载器
           - test_loader：测试数据加载器
           - args：包含超参数的命名空间（epochs, lr 等）
        '''
        self.model = model.to(get_device())
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.args = args
        '''
        4. 损失函数和优化器
           使用 CrossEntropyLoss（多分类标准损失）和 Adam 优化器。
           学习率从 args 中读取，默认为 1e-3。
        '''
        self.criterion: torch.nn.Module = torch.nn.CrossEntropyLoss()
        lr = args.lr if args else 1e-3
        self.optimizer: torch.optim.Optimizer = torch.optim.Adam(
            model.parameters(), lr=lr
        )
        self.start_epoch: int = 1
        self.best_acc: float = 0.0

        '''
        5. TensorBoard 日志
           TensorBoard 是 PyTorch 的可视化工具。
           可以实时查看训练损失、测试准确率等指标的变化趋势。
           启动命令：tensorboard --logdir=logs
           
           日志目录格式：logs/YYYYMMDD-HHMMSS
           每个训练运行都有一个唯一的目录，便于对比不同实验。
        '''
        log_dir = Path("logs") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.writer: SummaryWriter = SummaryWriter(str(log_dir))
        print(f"TensorBoard: tensorboard --logdir={log_dir.parent}")

        '''
        6. 自动加载最新 checkpoint
           如果存在之前的训练 checkpoint，自动加载以支持断点续训。
           这样可以中断训练后继续，而不需要从头开始。
        '''
        ckpt_path = Path("checkpoints") / "latest.pt"
        if ckpt_path.exists():
            self.load_checkpoint(ckpt_path)

    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        '''
        7. 保存检查点
           保存两个文件：
           - latest.pt：每次训练后都更新（用于断点续训）
           - best.pt：只有在准确率提高时才更新（用于部署）
           
           保存的内容包括：
           - epoch：当前轮数
           - model：模型的状态字典（可学习参数）
           - optimizer：优化器的状态（Adam 的动量和方差）
        '''
        state: dict[str, Any] = {
            'epoch': epoch,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        latest_path = Path("checkpoints/latest.pt")
        latest_path.parent.mkdir(exist_ok=True)
        torch.save(state, latest_path)
        if is_best:
            torch.save(state, Path("checkpoints/best.pt"))

    def load_checkpoint(self, path: Path | str) -> None:
        '''
        8. 加载检查点
           从文件中恢复模型和优化器的状态。
           注意：start_epoch 设置为 checkpoint epoch + 1，
           以便下一个训练轮次从正确的位置继续。
        '''
        state: dict[str, Any] = torch.load(path, weights_only=False)
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.start_epoch = state['epoch'] + 1
        print(f"Loaded checkpoint from epoch {state['epoch']}")

    def train_one_epoch(self, epoch: int) -> float:
        '''
        9. 训练一个 epoch
           遍历所有训练 batch，执行前向传播、损失计算、反向传播和参数更新。
           每 100 个 batch 打印一次进度信息。
           
           返回值：平均训练损失
        '''
        self.model.train()
        total_loss: float = 0.0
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
                print(
                    f"Train Epoch: {epoch} "
                    f"[{batch_idx * len(data)}/{len(self.train_loader.dataset)}] "
                    f"Loss: {loss.item():.6f}"
                )

        avg_loss = total_loss / len(self.train_loader)
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        return avg_loss

    def test(self, epoch: int) -> float:
        '''
        10. 测试一个 epoch
            在测试集上评估模型性能，计算准确率。
            使用 torch.no_grad() 禁用梯度计算以节省显存。
            
            返回值：测试准确率（百分比）
        '''
        self.model.eval()
        correct: int = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(get_device()), target.to(get_device())
                output, _ = self.model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        acc = 100.0 * correct / len(self.test_loader.dataset)
        print(f"\nTest Accuracy: {correct}/{len(self.test_loader.dataset)} ({acc:.2f}%)\n")
        self.writer.add_scalar("Accuracy/test", acc, epoch)
        return acc

    def run(self, epochs: int | None = None) -> None:
        '''
        11. 完整训练流程
            遍历所有 epoch，每个 epoch 执行训练和测试，
            保存 checkpoint，跟踪最佳准确率。
        '''
        n_epochs = epochs or (self.args.epochs if self.args else 15)
        for epoch in range(1, n_epochs + 1):
            avg_loss = self.train_one_epoch(epoch)
            acc = self.test(epoch)
            self.save_checkpoint(epoch)
            if acc > self.best_acc:
                self.best_acc = acc
                self.save_checkpoint(epoch, is_best=True)
        print(f"\n训练完成！最佳测试准确率: {self.best_acc:.2f}%")
