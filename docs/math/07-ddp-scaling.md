# DDP：算力线性、通信超线性

- 代码锚点: `step07/train_ddp.py`, `step07/trainer_ddp.py`
- 图: `../figures/08-ddp-scaling.png`

## 原理

数据并行每步做一次梯度 all-reduce。环状实现的代价约：

```
T_comm ≈ 2·(N−1)/N · S/B + α·log N
```

`S` 是梯度字节数，`B` 是链路带宽，`α` 是单跳延迟。总步时：

```
T_step ≈ T_compute/N + T_comm
```

## 推导（要点）

- 环 all-reduce 分两阶段（reduce-scatter + all-gather），每卡搬运 `2(N−1)/N·S` 字节。
- `T_compute/N` 随 N 下降，`T_comm` 随 N 上升（趋近 `2S/B`），所以加速比必然早于线性饱和。
- 由 `T_step(N)` 可解出"有效扩展上限"：当通信项等于计算项时，再加卡收益趋零。

## 几何

图 08：左图是步时随 worker 数变化（理想 1/N 与含通信两条线）；右图是加速比，明显低于线性参考线。

## 应用

- `train_ddp.py`：`torchrun` 启动；`trainer_ddp.py`：`DistributedSampler` 与 rank-0 写盘。
- 减小通信的常见手段：bf16 梯度、梯度压缩、ZeRO（Step 08）——都是直接改 `S`。

## 参考

- PyTorch Distributed: Experiences on Accelerating Data Parallel Training: <https://arxiv.org/abs/2006.15704>
- Horovod: fast and easy distributed deep learning in TensorFlow: <https://arxiv.org/abs/1802.05799>
- Stanford CS234（分布式训练与扩展）: <https://web.stanford.edu/class/cs234/>
