# utils.py
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import datetime

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 训练器类
class Trainer:
    '''
    能数说明：
    model:待训练的模型
    train_loader/test_loader:训练/测试数据加载器

    '''
    def __init__(self, model, train_loader, test_loader, args, checkpoint_dir="checkpoints"):
        # 模型绑定到设备
        self.model = model.to(get_device())
        # 保存数据加载器和参数
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.args = args
        # 定义损失函数
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        self.start_epoch = 1
        self.checkpoint_dir = Path(checkpoint_dir)

        # TensorBoard
        log_dir = Path("logs") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.writer = SummaryWriter(log_dir)
        print(f"TensorBoard: tensorboard --logdir={log_dir.parent}")

        # 自动加载最新 checkpoint
        ckpt_path = self.checkpoint_dir / "latest.pt"
        if ckpt_path.exists():
            self.load_checkpoint(ckpt_path)

    # 保存checkpoint
    def save_checkpoint(self, epoch, is_best=False):
        state = {
            'epoch': epoch,  # 当前训练的轮数
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(state, latest_path)
        if is_best:
            torch.save(state, self.checkpoint_dir / "best.pt")

    # 加载checkpoint
    def load_checkpoint(self, path):
        state = torch.load(path)
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.start_epoch = state['epoch'] + 1
        print(f"Loaded checkpoint from epoch {state['epoch']}")

    # 训练一轮
    def train_one_epoch(self, epoch):
        # 设置模型为训练模式
        self.model.train()
        total_loss = 0
        # 遍历训练数据加载器
        for batch_idx, (data, target) in enumerate(self.train_loader):
            # 将数据和标签移到设备上
            data, target = data.to(get_device()), target.to(get_device())
            '''
            # 标准训练五步流程
            (1) 清零梯度 
                PyTorch 默认会累积梯度（用于梯度累加等高级技巧）。
                但在每个 batch 开始前，必须清零上次的梯度，否则会错误叠加。
            '''
            self.optimizer.zero_grad()
            '''
            (2) 前向传播
                将输入 data 送入模型，得到预测输出（logits）。
                例如：对于 10 类分类，output 形状为 [batch_size, 10]。
            '''
            output = self.model(data)
            '''
            (3) 计算损失
                self.criterion 通常是 CrossEntropyLoss。
                它自动对 logits 做 softmax 并计算交叉熵损失。
                loss 是一个标量（0 维张量）。
            '''
            loss = self.criterion(output, target)
            '''
            (4) 反向传播
                自动计算损失对所有可训练参数的梯度（通过链式法则）。
                梯度会存储在每个参数的 .grad 属性中。
            '''
            loss.backward()
            '''
            (5) 优化器更新参数
                使用当前梯度（如 Adam 算法）更新模型参数。
                完成一次参数迭代。
            '''
            self.optimizer.step()
            '''
            6. 累计损失 & 定期打印
                loss.item()：将单元素张量转为 Python 浮点数（避免内存泄漏）。
                每 100 个 batch 打印一次进度和当前 batch 的 loss。
            '''
            total_loss += loss.item()
            if batch_idx % 100 == 0:
                print(f"Train Epoch: {epoch} [{batch_idx*len(data)}/{len(self.train_loader.dataset)}] Loss: {loss.item():.6f}")

        '''
        7. 计算平均损失并记录到 TensorBoard
            len(self.train_loader) = 总 batch 数（不是样本数！）。
            因此 avg_loss 是每个 batch 的平均 loss，近似代表该 epoch 的整体训练 loss。
            self.writer.add_scalar(...) 将该值写入 TensorBoard，方便后续可视化训练曲线。
        '''
        avg_loss = total_loss / len(self.train_loader)
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        # 8. 返回平均损失
        return avg_loss

    def test(self, epoch):
        '''
        切换模型到评估模式
            关键作用：让 Dropout 和 BatchNorm/LayerNorm 知道“我现在不是训练”，行为立刻切换
            Dropout：训练时随机丢，eval 时全部保留
            BatchNorm：训练时用当前 batch 统计，eval 时用全局运行均值/方差
            不写这行？→ 准确率暴跌 5～10%（因为 dropout 还在乱丢）
        '''
        self.model.eval()
        # 统计预测正确的样本数
        correct = 0
        '''
        关闭梯度计算（最重要的一行！）
        为什么？测试时根本不需要反向传播
            好处三连：
            省显存（大模型能省 30～50%）
            提速 20～30%
            避免不必要的 autograd 图构建
        '''
        with torch.no_grad():
            # 遍历整个测试集（MNIST 是 10000 张，batch_size=1000 → 10 个 batch）
            for data, target in self.test_loader:
                # 把数据和标签搬到 GPU（如果有的话）
                data, target = data.to(get_device()), target.to(get_device())
                '''
                前向传播得到 logits（10 维向量）
                形状：(batch_size, 10)
                比如第 i 张图输出 [2.1, -0.3, 8.9, ..., -1.2] → 代表模型认为它是数字 2 的概率最高
                '''
                output = self.model(data)
                '''
                取每一行最大值的索引 → 预测类别
                dim=1 表示在类别维度（第 1 维）上取 argmax
                输出形状：(batch_size,) 例如 tensor([7, 2, 1, ...])
                '''
                pred = output.argmax(dim=1)
                '''
                神级链式写法，一行干三件事：
                    pred.eq(target) → 逐元素比较，返回布尔张量 [True, False, True, ...]
                    .sum() → 把 True 转成 1 求和 → 得到本 batch 正确的数量
                    .item() → 从 tensor 取出 python 标量（才能和 correct 相加）
                '''
                correct += pred.eq(target).sum().item()

        # 计算整体准确率
        # len(self.test_loader.dataset) = 10000（MNIST 测试集大小）
        acc = 100. * correct / len(self.test_loader.dataset)
        print(f"\nTest Accuracy: {correct}/{len(self.test_loader.dataset)} ({acc:.2f}%)\n")
        # 把准确率写进 TensorBoard，横轴是 epoch，纵轴是 %
        # 打开 tensorboard 就能看到漂亮的上升曲线
        self.writer.add_scalar("Accuracy/test", acc, epoch)
        return acc
