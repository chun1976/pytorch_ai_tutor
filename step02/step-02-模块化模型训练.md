# Step 02：把训练逻辑拆成可复用的 Trainer

**目标**：把 Step 01 里写死在一个脚本中的训练循环，改造成
`train.py`（入口/数据/模型）+ `utils.py`（`Trainer`：训练、评估、checkpoint、
TensorBoard）的分层结构，并支持**断点续训**。

**前置**：完成 Step 01，知道 `zero_grad → forward → loss → backward → step`。

---

## 1. 为什么要拆

Step 01 的 `mlp_tutorial.py` 把数据、模型、训练循环、评估、保存全部放在一起。
每换一个模型或实验就要复制整个脚本，且很难保证"保存/恢复逻辑"一致。

Step 02 的边界：

| 层 | 文件 | 负责 | 不负责 |
|---|---|---|---|
| 入口 | `train.py` | 解析参数、构造 DataLoader 与模型 | 训练细节、checkpoint 格式 |
| 训练器 | `utils.py` | 设备、优化器、损失、单轮训练/测试、checkpoint、日志 | 模型结构、数据路径 |
| 教学注释版 | `train-explain.py`、`utils-explain.py` | 与主代码逻辑一致，逐段解释 | 不参与运行 |

---

## 2. `train.py`：入口只做三件事

### 2.1 参数

```python
parser.add_argument('--batch-size', type=int, default=128)
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=1e-3)
```

### 2.2 模型（仍是最小的 MNIST MLP）

```python
class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

与 Step 01 相比，只是把三层层叠写成 `nn.Sequential`，便于后续在 Step 03 替换为 ViT。

### 2.3 训练主循环

```python
model = MLP()
trainer = Trainer(model, train_loader, test_loader, args)

best_acc = 0.0
for epoch in range(trainer.start_epoch, args.epochs + 1):
    trainer.train_one_epoch(epoch)
    acc = trainer.test(epoch)
    trainer.save_checkpoint(epoch)          # 每轮覆盖 latest.pt
    if acc > best_acc:
        best_acc = acc
        trainer.save_checkpoint(epoch, is_best=True)   # 只在变好时写 best.pt
```

关键点：循环从 `trainer.start_epoch` 开始，而不是从 1 开始——如果
`checkpoints/latest.pt` 存在，`Trainer.__init__` 会自动加载并设置
`start_epoch = saved_epoch + 1`，实现续训。

> 注意：`best_acc` 是本次进程内的局部变量；续训后重新从 0 开始累计，
> 仅影响 `best.pt` 的写入判断，不影响 `latest.pt` 的保存与恢复。

---

## 3. `utils.py`：Trainer 内部

### 3.1 初始化

```python
self.model = model.to(get_device())
self.criterion = torch.nn.CrossEntropyLoss()
self.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
log_dir = Path("logs") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
self.writer = SummaryWriter(str(log_dir))
```

- `get_device()`：有 CUDA 用 CUDA，否则 CPU；
- 日志目录是 `logs/<时间戳>/`（不是 `runs/`）；TensorBoard 命令：
  `tensorboard --logdir=logs`；
- 自动加载 `checkpoints/latest.pt`（如果存在）。

### 3.2 checkpoint 格式

```python
state = {
    'epoch': epoch,
    'model': self.model.state_dict(),
    'optimizer': self.optimizer.state_dict(),
}
torch.save(state, self.checkpoint_dir / "latest.pt")
if is_best:
    torch.save(state, self.checkpoint_dir / "best.pt")
```

保存模型参数与优化器状态（续训时保留动量等状态），保存前会 `mkdir(parents=True, exist_ok=True)`。
加载使用 `torch.load(path, map_location="cpu", weights_only=False)`，避免只在 GPU 上保存的
checkpoint 在 CPU 机器上打不开。

### 3.3 单轮训练与测试

```python
def train_one_epoch(self, epoch: int) -> float:
    self.model.train()
    ...
    self.writer.add_scalar("Loss/train", avg_loss, epoch)
    return avg_loss

def test(self, epoch: int) -> float:
    self.model.eval()
    with torch.no_grad():
        ...
    self.writer.add_scalar("Accuracy/test", acc, epoch)
    return acc
```

- `model.train()` / `model.eval()` 切换 Dropout、BatchNorm 等层的行为；
- 返回的 loss 是**每 batch 平均**的近似值（`total_loss / len(train_loader)`）；
- 测试准确率返回百分数（0–100），与 `train.py` 的打印一致。

---

## 4. 运行

```bash
cd step02
CUDA_VISIBLE_DEVICES="" python train.py --epochs 10 --lr 1e-3 --batch-size 128
```

- 默认会在 `./checkpoints/` 自动续训：第一次跑 `latest.pt` 不存在，从 epoch 1 开始；
  再跑一次会打印 `Loaded checkpoint from epoch 10` 并从 epoch 11 开始，因此
  想从头训练请先删除 `checkpoints/latest.pt`；
- 日志：`logs/YYYYMMDD-HHMMSS/`，用 `tensorboard --logdir=logs` 查看；
- 预期测试准确率：**>97%**（MLP + 归一化；CPU 约十几秒/轮）。

---

## 5. 测试

```bash
cd ..
.env/bin/python -m pytest tests/test_step02_trainer.py -q
```

测试用 mock 的 TensorBoard 和 dummy DataLoader，覆盖：设备选择、初始化、
`latest.pt`/`best.pt` 保存与加载、续训 epoch、单轮 loss 与准确率范围。

---

## 6. 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| 再次运行没有从 epoch 1 开始 | 自动加载了 `checkpoints/latest.pt` | 删除 `latest.pt` 或调大 `--epochs` |
| 找不到 TensorBoard 日志 | 日志在 `logs/` 不是 `runs/` | `tensorboard --logdir=logs` |
| CPU 上加载 GPU checkpoint 报错 | 缺 `map_location` | 本代码已传 `map_location="cpu"` |
| import tensorboard 失败 | 未安装依赖 | `pip install -r requirements.txt` |

---

## 7. 与下一步的衔接

Step 03 会把 `train.py` 中的 `MLP` 换成 `VisionTransformer`，`utils.py` 的
`Trainer` 结构与 checkpoint 约定保持不变；Step 05 再引入归一化与高级优化，
Step 07 把单进程训练扩展为 DDP。数学视角：
[docs/math/01-mlp-decision-boundary.md](../docs/math/01-mlp-decision-boundary.md)
