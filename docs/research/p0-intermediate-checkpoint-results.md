# P0-followup 结果：Replay 中间 checkpoint 的 Test Pareto 验证

> **状态：FROZEN 协议 + Gate 3 通过 + Gate 4 T4 实验完成（2026-12-25）。**
> **顶层 verdict：`not_confirmed`**（未发现中间 checkpoint 优于最终 step1000）。
> 协议：`docs/research/p0-intermediate-checkpoint-preregistration.md`；实现审查：
> `docs/research/p0-intermediate-checkpoint-implementation-review.md`。

## 1. 运行与完整性

| 项 | 值 |
|---|---|
| Kaggle kernel | `waynechun/torch-ai-tutor-domain-replay-p0`（version 1） |
| 平台 / 代码 | Kaggle 单卡 Tesla T4；commit `c60b42e` |
| 运行时间 | `domain_replay_p0.py` 807.5 s（约 13.5 分钟；≤30 分钟预算） |
| 数据校验 | 8 个数据文件 SHA 与 frozen 合约全部匹配（`data_match.all_match=true`） |
| 教师校验 | 三档教师 SHA 全部匹配；三档归档 gate 均 `passed=true`（ΔCE −0.346687 CI [−0.349784,−0.343527]） |
| 基线校验 | 三个冻结基线 `.npz` SHA 全部匹配 |
| 最终点复现 | step1000 与归档 `replay_kd` 最终块：`max_abs_diff=1.05e-5`、`max_mean_ce_delta=2.86e-7`，容差 1e-3 → **passed** |
| 测试集规模 | domain_test 3,121 块；general_test 3,136 块（129-token 窗口/stride 128） |

## 2. 主结果：`not_confirmed`

- **H_P0a（严格 Pareto 支配最终 step1000）**：**False**
- **H_P0b（中间步同时满足 Benefit≥50% + Retention≥80%）**：**False**
- **单轴改善（partial）**：**False**
- **顶层 verdict**：**`not_confirmed`**

对全部 3 个配置，所有中间 checkpoint（200/400/600/800）在 domain_test 与 general_test
上的 CE **都高于（差于）最终 step1000**；最终 step1000 在两个轴上都最优。
逐块配对 bootstrap 检验显示中间步与最终步的差异方向均为“中间步更差”，没有中间步满足
支配或双阈值条件。

### 2.1 三档配置各 checkpoint 指标

`Benefit = 1 − gap_replay/gap_domain`；`Retention Δ = mean_ce(replay)−mean_ce(domain_base)`；
`ΔH1_control = −0.068102`（双阈值要求 retention Δ ≤ −0.054482）。

| 配置 | step | General PPL | Domain PPL | Benefit（gap 缩小） | Benefit passed | Retention Δ（vs base） | Retention passed |
|---|---:|---:|---:|---:|---|---:|---|
| uniform20 (#21b) | 200 | 15.841 | 12.460 | −92.75% | no | +0.651586 | no |
| | 400 | 11.525 | 8.905 | −13.50% | no | +0.315670 | no |
| | 600 | 9.887 | 7.475 | +24.72% | no | +0.140586 | no |
| | 800 | 9.008 | 6.755 | +47.91% | no | +0.039295 | no |
| | **1000** | **8.484** | **6.336** | **+62.84%** | **yes** | **−0.024789** | **no** |
| uniform10 (#21c) | 200 | 16.662 | 12.312 | −105.34% | no | +0.639578 | no |
| | 400 | 12.228 | 8.645 | −28.24% | no | +0.286033 | no |
| | 600 | 10.683 | 7.273 | +5.42% | no | +0.113134 | no |
| | 800 | 9.936 | 6.598 | +23.48% | no | +0.015813 | no |
| | **1000** | **9.216** | **6.174** | **+42.23%** | **no** | **−0.050571** | **no** |
| late10 (#21d) | 200 | 17.892 | 11.921 | −123.09% | no | +0.607320 | no |
| | 400 | 13.708 | 8.326 | −56.71% | no | +0.248404 | no |
| | 600 | 10.503 | 7.114 | +9.65% | no | +0.091055 | no |
| | 800 | 9.322 | 6.569 | +39.38% | no | +0.011323 | no |
| | **1000** | **8.621** | **6.180** | **+58.85%** | **yes** | **−0.049643** | **no** |

- 最终 step1000 的 Benefit/Retention 与归档 #21b/#21c/#21d 完全一致（复现通过）；
- 中间步不仅未达到双阈值，且在两个轴上均比最终 step1000 差；因此不存在隐藏的更优中间
  test Pareto 点（在本协议三档配置/三个种子/固定步点下）。

## 3. 判定与解释

| 条款 | 结果 |
|---|---|
| 数据/教师/基线 SHA | 全部匹配 |
| 教师 gate | 三档均通过 |
| 最终点复现 | 通过（max_abs_diff 1.05e-5 ≤ 1e-3） |
| H_P0a 严格支配 | False |
| H_P0b 中间步双阈值 | False |
| 单轴显著改善 | False |
| 顶层 verdict | **`not_confirmed`** |

**结论：** P0 遗留问题（“中间 checkpoint 是否在 test 上更优”）已被验证并**关闭**：在已测
三档 Replay 配置下，最终 step1000 是最优点；不存在中间 checkpoint 在 Benefit/Retention
两轴上同时或单轴优于最终 step1000。此前的“中间 test Pareto 未验证”局限现在有实验结论支撑，
可更新为已解决（负结果）；历史 #21/#21b/#21c/#21d/#22 结果与阈值未修改。

## 4. 完整可验证数据包

归档于 `step29/results/`（checkpoints 留在 Kaggle 输出，SHA 记录在 manifest/provenance）：

| 文件 | 作用 |
|---|---|
| `p0_intermediate.json` | 结果（verdict/H_P0a/H_P0b/configs/90-block 指标/reproduction/dev_curves 引用） |
| `p0_intermediate_blocks.npz` | 原始 per-block CE：3 配置 × 3 seeds × 5 steps × 2 splits = **90 个数组**（float64） |
| `p0_intermediate_provenance.json` | 数据/教师/基线 SHA、代码指纹、命令、产物 SHA |
| `p0_intermediate_manifest.json` | T4 环境、checkpoints 45 个 SHA（`domain_replay_p0_out/checkpoints/`，不入库） |
| `p0_intermediate_verify.json` | P4 重算校验（`ok=true, errors=[]`） |

关键 SHA：
- blocks `750e6635b062a08f822923d351050b538204e185e73f6044f7a681edf1bee345`
- result `a5d520c9c5fdd769b089238839936ebe0d26215b69acf4b97e3a6eb586afb914`
- provenance `f98992b2167bcf3e3cafaa014d3505ef1915914224e257f52846ede826eff87c`
- manifest `80145c0b556999066a91b3d73e8dc2ee07a554c68df667925fe1e1ef655df41e`

验证命令：

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
.env/bin/python step29/verify_p0_intermediate.py --check-fingerprints
# ok=true, errors=[]
```

## 5. 局限

1. 只重训 `replay_kd` 臂；未重训基线臂的中间权重（基线使用各配置归档最终块）；
2. 只覆盖 #21b/c/d 三档 Replay 配置、单领域 IMDb、0.51M 学生、1000 步、单组 α/T；
3. checkpoint 步点固定 200/400/600/800/1000，不排除更细步点存在其他点；
4. 仅 3 seeds；结论不外推到更大模型/真实场景；GPU 非确定性在复现容差内（1.05e-5）。
