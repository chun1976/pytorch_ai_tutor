# E2 复测预注册：修正 KL 缩放 + 更强教师 + 更大预算

> 在跑实验**之前**写死协议与判据；跑完只填结果，不改判据。

## 为什么要复测

原 E2（2026-12-14，`step29/results/distill.json`）结果：蒸馏学生 PPL **154.5** vs
纯 CE 基线 **101.2**，判定 refuted。复盘实现发现两个混杂因素：

1. **KL 缩放错误**：`F.kl_div(..., reduction="batchmean")` 对 `(B, T, V)` 只按 `B` 求平均，
   等价于把逐 token KL 放大了 `T=128` 倍，KL 项压过 CE；
   旧结果的键 `ce_delta_distill_minus_base` 实际保存的是 `base - distill`（符号也与键名相反），
   但两种写法都表明蒸馏 CE 比基线高 0.42，判定仍是负结果；新代码按键名语义计算；
2. **教师太弱/预算太小**：教师是 step12 `tiny`（3.1M，仅 200 步），学生只训 200 步，
   教师相对学生的容量与训练优势都不充分。

## 假设

H1：修正 KL 为**逐 token 平均**（`sum over V` 后对 `B*T` 求均值，再乘 `T²`），
换用训练更充分的 `small` 教师（约 10M），学生预算扩到 1000 步后，
**蒸馏学生的验证 CE 低于同初始化纯 CE 基线**（`ce_distill - ce_base < 0`，95% CI 上界 < 0）。

## 方法

- **数据**：Kaggle 内核内用 `step12/prepare_corpus.py --source local --chars 200000`
  生成 train/val，`tokenizer.py --mode char --vocab-size 1024`（与 Step 29 Kaggle 回退一致）。
- **教师**：`step12/train_pretrain.py --preset small`（d384 / 6 层 / GQA，约 10M），
  T4 上 1200 步、batch 16、seq 256、grad_accum 1、lr 3e-4、seed 42；取验证 loss 最优的 checkpoint。
- **学生**：沿用 E2 的 0.51M 配置（d128 / 2 层 / GQA / ffn 352），同 seed 初始化；两臂使用
  完全相同的批次顺序。
- **两臂**（学生 1000 步，batch 8，seq 128，lr 3e-4，T4）：
  1. `distilled`：loss = `0.5 * CE + 0.5 * KL(student/T || teacher/T) * T²`，T=2；
  2. `baseline`：loss = `CE`（同参数量、同初始化、同批次、同步数）。
- **指标**：验证集每 128 token 一个连续块，共 **96 块**；逐块 CE 配对，
  bootstrap 2000 次；同时报告教师在同一批块上的 PPL（确认教师确实更强）。
- **判定正确答案**：`ce_delta = CE(distilled) - CE(baseline)`；负值表示蒸馏更好。

## 判据

| 结果 | 判定 |
|---|---|
| `ce_delta` 95% CI 上界 < 0 | confirmed（蒸馏优于基线） |
| `ce_delta` 95% CI 下界 > 0 | refuted（蒸馏显著更差） |
| CI 跨 0 | inconclusive |

操纵检查：若教师 PPL 不低于学生基线 PPL，则"更强教师"前提不成立，结果只作描述。

## 停止条件

单次运行；不追加 seed；CI 跨 0 不改判据。

## 实现缺陷修订记录（跑前发现，2026-12-17）

第一次实现运行（结果存 `step29/results/e2_retest_invalid_shift.json`，**作废**）暴露了
另一个独立于 KL 缩放的 bug：`GPT.forward` 内部已经做了一次 shift
（`logits[:, :-1]` 对 `labels[:, 1:]`），而 `distill.py` 传入的 `labels` 又提前切了一次
（`chunk[:, 1:]`），造成双重 shift：

- 学生训练时目标变成"向后错一位"的 token，CE 与 KL 目标冲突；
- 教师评测时用下一 token 能力去对"错一位"的标签，教师 PPL 被算成 4159（训练日志的验证
  PPL 仅 39–62），操纵检查不成立。

修订（在正式重跑前写死）：

1. `inputs` 与 `labels` 都传完整 `seq+1` chunk，由 `GPT.forward` 内部统一 shift；
2. KL 只比较 `logits[:, :-1]`（与 CE 目标同一批位置），并保持逐 token 平均；
3. 验证集 `load_ids` 与 `train_pretrain.PackedDataset` 一致，每条文档加 `<bos>` / `<eos>`；
4. 教师取验证最优 checkpoint。

修订后按上面的同一判据正式运行一次，结果填入下方。

## 已知局限（事先声明）

- 语料仅 ~20 万字符且由 ~2.5 万字符去重语料重复得到，规模远小于真实预训练；
- 教师/学生仍很小（~10M / 0.51M），结论只说明"该规模与预算下修正实现后蒸馏是否有效"；
- 只测 T=2、alpha=0.5 一个配置，不做温度/权重扫参。

---

## 结果（正式运行：2026-12-17，Kaggle T4，单次）

| 项 | 值 |
|---|---|
| 教师 / 学生参数 | 9,869,184（`small`）/ 511,616 |
| 学生预算 | 1000 步（batch 8，seq 128，lr 3e-4），26.4 s（cuda） |
| 验证块 | 96 块 × 128 token |
| 教师 PPL | **52.925**（训练日志最佳 val PPL 38.85，末步 62.46） |
| 蒸馏 PPL（α=0.5, T=2，逐 token KL） | **31.246** |
| 纯 CE 基线 PPL | **28.455** |
| CE 差（蒸馏 − 基线） | **+0.0936**，95% CI **[+0.0751, +0.1122]** |
| 判定 | **refuted**（蒸馏显著更差） |

**操纵检查未通过**："更强教师"前提不成立——教师在同一批验证块上的 PPL（52.9）高于
学生基线（28.5）。训练日志显示教师在 20 万字符重复语料上强烈过拟合：
train loss 0.041，val_loss 在 step 300 最优 3.66（PPL 38.85），随后升到 4.13（PPL 62.46）；
0.51M 的简单学生反而泛化更好。因此本次结果只能说明：**在修正 KL 缩放与标签 shift 后，
用这个"验证集上并不比学生强"的教师做蒸馏仍然有害**，不能用来回答"真正更强的教师是否有用"。

证据：
- `step29/results/e2_retest.json`（正式结果）
- `step29/results/e2_retest_teacher.json`（教师训练曲线与配置，最佳 val_loss 3.6596）
- `step29/results/e2_retest_invalid_shift.json`（首轮作废结果，见上方修订记录）

结论：E2 在"更大预算 + 修正两处实现 bug"下仍为负结果；下一步若再试，必须先保证教师
在**同一验证块**上显著优于学生基线（例如用不重复语料/早停/更大数据），否则蒸馏测试
不成立。该局限已保留，不调参重跑。

**后续（2026-12-18）**：按该结论改用不重复 WikiText-103 三方切分与“有效教师”门槛做了
`E2-retest-2` 预注册复测，门槛通过后 3-seed 测试判定 **confirmed**；见 `docs/research/E2-retest-2.md`。本文件保留为 v1 负结果记录。
