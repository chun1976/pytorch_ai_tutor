# MDP、折扣与记忆衰减

- 代码锚点: `step22/memory.py`, `step22/knowledge.py`
- 图: `../figures/20-discount-decay.png`

## 原理

Agent 的交互被建模为马尔可夫决策过程 `(S, A, P, R, γ)`，目标是最大化折扣回报：

```
G_t = Σ_{k≥0} γ^k r_{t+k},     0 ≤ γ < 1
```

记忆系统面对同样的"信用分配"问题：一条旧记忆该保留多少权重？用指数衰减近似：

```
w(Δt) = exp(−Δt / τ)
```

`τ` 是半衰期参数（`τ·ln2` 天后权重减半）。

## 推导（要点）

- 等比级数给出折扣回报的上界：`G_t ≤ R_max / (1−γ)`，这是"折扣 = 有效视野"的来源。
- 指数衰减是唯一满足"无记忆性"的连续衰减：`w(t+s) = w(t)w(s)`，对应记忆的"年龄"可加。
- Step 22 的实现用 `support`（证据计数）+ `supersede margin`（冲突阈值）替代纯时间衰减：
  被反复证实的事实更慢被忘掉，与"频率优先于新鲜度"的工程直觉一致。

## 几何

左图：`γ=0.9` 时 20 步后权重只剩 0.12、100 步后 2.7e-5；`γ=0.99` 时 100 步仍有 0.37，视野明显更长。
右图：`τ=7/30/90` 天的记忆权重曲线，`w=0.5` 的横线标出半衰点。

## 应用

- `memory.py`：`ttl_days`、`evidence`、`decay` 决定检索时的权重与淘汰顺序。
- `knowledge.py`：`supersede margin` 决定新事实能否取代旧事实（不足则记 `conflict`）。
- 与 Step 26 一致：归档而非删除，保留可追溯性。

## 参考

- Sutton & Barto（MDP 与折扣）: <http://incompleteideas.net/book/the-book.html>
- MemoryAgentBench（长程记忆的检索/遗忘评测）: <https://arxiv.org/abs/2507.05257>
- Stanford CS234（强化学习课程，折扣与信用分配）: <https://web.stanford.edu/class/cs234/>
