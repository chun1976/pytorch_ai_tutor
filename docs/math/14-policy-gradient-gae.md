# 策略梯度、GAE 与 KL 约束

- 代码锚点: `step14/ppo_train.py`, `step14/rollout.py`, `step14/rewards.py`
- 图: `../figures/18-gae-lambda.png`

## 原理

策略梯度把"期望回报"对参数求导，得到可采样的估计：

```
∇_θ J = E_{τ~π_θ}[ Σ_t ∇_θ log π_θ(a_t|s_t) · A_t ]
```

`A_t` 是优势（比平均水平好多少）。用价值函数 `V(s)` 做基线可以降方差而**不引入偏差**：

```
A_t = r_t + γV(s_{t+1}) − V(s_t)          # TD 残差 δ_t
```

GAE 把多步残差做指数加权，用 `λ` 在偏差与方差之间滑动：

```
A_t^GAE(λ) = Σ_{k≥0} (γλ)^k δ_{t+k}
```

PPO 再用比值裁剪把更新限制在信任域内，并对 `π_ref` 加 KL 惩罚。

## 推导（要点）

- 优势的期望为零：`E_{a~π}[∇logπ · b(s)] = b(s)·∇Σπ = 0`，所以基线不改变梯度期望。
- GAE 的两端：`λ=0` 退化为单步 TD（低方差、高偏差）；`λ=1` 是蒙特卡洛（无偏、高方差）。

## 几何

左图：同一条轨迹下，`λ` 越大，优势把越远的奖励计入当前决策——信用分配的"视野"变长。
右图：对奖励做自举重采样后，优势估计的标准差随 `λ` 上升（示意，非严格定理）。

## 应用

- `rollout.py`：采样 + 记录 `logπ` + 计算 GAE。
- `ppo_train.py`：裁剪目标 + KL 项；`rewards.py` 提供规则/长度/RM 奖励。
- 实测备注（Step 14）：tiny 模型上奖励曲线平坦，机制正确但效应量测不出——已记入 `docs/research/RESEARCH_LOG.md`。

## 参考

- Sutton & Barto, Reinforcement Learning: An Introduction: <http://incompleteideas.net/book/the-book.html>
- High-Dimensional Continuous Control Using GAE: <https://arxiv.org/abs/1506.02438>
- OpenAI Spinning Up（策略梯度与 GAE 教程）: <https://spinningup.openai.com/>
