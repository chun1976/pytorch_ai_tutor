# E2 复测 v2 预注册：有效教师门槛 + 三方切分 + 3-seed 配对

> 在跑实验**之前**写死数据、模型、判据与停止规则；跑完只填结果，不改判据。
> 依据：`docs/research/E2-retest.md`（v1 复测因重复语料导致教师 PPL 高于学生基线，
> 操纵检查失败）与 `GLOSSARY.md` 的“有效教师”定义。

## 1. 目标与假设

在**不重复语料**上，先检验教师是否在同配置学生基线上构成**有效教师**；只有通过门槛，
才检验蒸馏（软标签 KD）相对于纯 CE 学生基线的效果。

- **H1（主）**：在教师通过 `dev` 有效性门槛后，蒸馏学生测试集 CE 低于同初始化/同批次/
  同步数的纯 CE 基线学生，即 `delta = CE_distill - CE_baseline < 0`。
- **H0 判定**：配对块级 bootstrap 95% CI 上界 < 0 且 3 个 seed 均值都 < 0 → **confirmed**；
  CI 下界 > 0 → **refuted**；否则 **inconclusive**。
- **操纵检查**：若教师在 `dev` 上未显著优于 3 个基线学生的平均 CE，记
  `verdict = "manipulation_failed"`，**不训练蒸馏臂、不评测 test、不写 confirmed/refuted**。

## 2. 数据与切分（先切分，再训练 tokenizer）

- 来源：`wikitext-103-raw-v1`（HuggingFace `datasets`，在 Kaggle 内核内下载；记录 URL/config、
  原始字符数）。
- 构建器：`step18/build_corpus.py` 新增可选 `--dev-chars` / `--test-chars`（默认 0 保持旧行为）。
  - 先去重、清洗（沿用 Step 18 `clean_lines` / `dedupe`），固定 `seed=42` 打乱；
  - 三方切分：95% train / 2.5% dev / 2.5% test（`n_train = int(n*0.95)`，
    `n_dev = int(n*0.025)`，其余 test），再从各池用 `take_until` 截取字符预算；
  - 目标：`train = 8,800,000`、`dev = 400,000`、`test = 400,000` 字符；
  - 三个 split 互不重叠（`overlap_lines = 0`），且**不重复**（每个 split 只取一次）；
  - 归档 `corpus_stats.json`、三个文件的 SHA256 与行数。
- Tokenizer：`step12/tokenizer.py --mode char --vocab-size 1024`，**只用 train.txt 训练**；
  教师与学生共用同一 tokenizer。每条文档在训练/评测前统一加 `<bos>/<eos>`（与
  `train_pretrain.PackedDataset` 一致）。

## 3. 模型与预算

- **教师**：`step12/train_pretrain.py --preset small`（d384 / 6 层 / GQA，约 9.87M），
  T4 单卡，1200 步、batch 16、seq 256、grad_accum 1、lr 3e-4、seed 42；
  `val.txt = dev.txt`，按 `dev` loss 选 `best.pt`（早停只影响 checkpoint 选择，不提前终止步数）。
- **学生**（两臂相同）：`distill.build_student`，d128 / 2 层 / GQA / ffn 352，约 0.51M；
  固定 1000 步、batch 8、seq 128、lr 3e-4、AdamW、clip 1.0。
  - **seed 集合**：`42, 43, 44`（固定）；
  - 两臂同 seed 共享初始化与批次起点/采样序列（`batches(..., rng=Random(seed))`）；
  - 教师训练前后不改变学生预算；学生不做早停，主判据用 1000 步最终模型；
  - 每 200 步在完整 `dev` 上记录 CE 曲线（仅诊断，不用于挑 checkpoint）。
- **蒸馏 loss**（`step29/distill.py::kd_loss`）：
  `loss = alpha * CE(student) + (1-alpha) * token_mean_KL(student/T || teacher/T) * T^2`，
  `alpha=0.5, T=2`；教师 `eval()` 且 `torch.no_grad()`；KL/CE 只比较 `logits[:, :-1]`
  与下一 token 目标；基线 `alpha=1.0` 仅 CE。

## 4. 评测口径

- 块：连续 129 token 窗口、步长 128（目标 token 不重叠），对全部完整块评测（不再只用前
  96 块）；每块 CE = 该块 128 个目标 token 的平均交叉熵。
- 所有模型均 `eval()`、`torch.no_grad()`；块级 CE 以 batch 前向计算，逐块输出。
- PPL = `exp(mean(CE))`（仅作报告；统计检验用块级 CE）。
- bootstrap：对块索引重采样 2000 次（`seed=42`），取 2.5%/97.5% 分位；报告均值与 95% CI。

### 4.1 有效教师门槛（只用 `dev`）

1. 教师 `best.pt` 在全部 `dev` 块上的 CE：`ce_teacher(b)`；
2. 3 个基线学生（seed 42/43/44，1000 步）在相同 `dev` 块上的 CE：`ce_base_s(b)`；
3. `baseline_mean(b) = mean_s ce_base_s(b)`；
4. `delta_gate(b) = ce_teacher(b) - baseline_mean(b)`；
5. 通过条件：`mean(delta_gate) < 0` 且 2000 次块级 bootstrap 95% CI 上界 < 0；
   另报告教师对每个基线 seed 的差值和 CI。

### 4.2 最终 H1 判据（**仅在门槛通过后**使用 `test`）

1. 教师训练/门槛/蒸馏训练均不读取 `test`；门槛通过后才读取 `test` 并评测；
2. 逐 seed 逐块 `delta_s(b) = ce_distill_s(b) - ce_base_s(b)`；
3. 跨 seed 按块平均：`d(b) = mean_s delta_s(b)`；
4. 对 `d(b)` 做 2000 次块级 bootstrap，得到均值与 95% CI；
5. `confirmed` 需同时满足：`ci_high < 0` 且 3 个 seed 的 `mean_b delta_s(b)` 都 < 0；
   `refuted` 若 `ci_low > 0`；否则 `inconclusive`。每个 seed 的 delta/CI 与 PPL 必须报告。

## 5. 停止条件

- 单次运行；不追加 seed、不改 `alpha/T`、不按 test 结果调参；
- `dev` 门槛失败即停止并归档 `manipulation_failed`；
- 若内核超过 30 分钟训练预算或异常，则归档已产生日志/指纹并记录失败原因，不伪造结果。

## 6. 产物与指纹

- 结果：`step29/results/e2_retest_v2.json`（含 verdict、gate、per-seed test delta/CI、PPL、
  dev 曲线、配置、教师训练摘要）；
- teacher 训练记录：`step29/results/e2_retest_v2_teacher.json`；
- 来源：`step29/results/e2_retest_v2_provenance.json`（代码指纹、数据 SHA256、corpus stats）；
- 旧文件 `e2_retest*.json` **不改写**；所有结果提交前核对指纹与 JSON 完整性。

## 7. 已知局限（事先声明）

- char-level tokenizer + 8.8M 训练字符仍是小规模教学实验，结论不外推到大规模预训练；
- 只测 `alpha=0.5, T=2` 一组蒸馏超参；不扫温度/权重；
- 非重叠块 bootstrap 假设块间近似可交换；相邻自然文本存在相关性，CI 可能略乐观；
- 95/2.5/2.5 三方切分固定 seed，换语料/seed 需新预注册。

---

## 结果（2026-12-18，Kaggle T4，单次运行）

### 数据与指纹

- `wikitext-103-raw-v1`（`Salesforce/wikitext`）构建三方切分：源字符 87,286,461、唯一行 408,487；
  - train：8,799,753 字符 / 40,826 行
  - dev：399,963 字符 / 1,875 行
  - test：399,689 字符 / 1,839 行
  - `overlap_train_dev = overlap_train_test = overlap_dev_test = 0`
- 训练 tokenizer 仅用 train；语料 SHA256 见 `step29/results/e2_retest_v2_provenance.json`；
  代码指纹与提交 `d312177` 一致（`e2_retest_v2.py a39141fbfb`、`distill.py b9d4249c4b`、
  `build_corpus.py 70c8454eeb`）。

### 有效教师门槛（`dev`，3,139 块）

| 项 | 值 |
|---|---|
| 教师 / 学生参数 | 9,855,360（`small`）/ 507,008 |
| 教师训练 | 1,200 步，best `dev` loss **1.5668**，取 `best.pt` |
| `dev` PPL（教师 / 基线 3-seed 均值） | **5.154** / 7.200（基线末点 dev CE 均值 1.9742） |
| `teacher − baseline_mean` CE | **−0.334459**，95% CI **[−0.338683, −0.330135]** |
| per-seed 差值 CI | 42: [−0.3425, −0.3335]；43: [−0.3453, −0.3365]；44: [−0.3287, −0.3201] |
| 门槛 | **通过**（均值 < 0 且 CI 上界 < 0） |

### 最终 H1（`test`，3,136 块）

| seed | 蒸馏 PPL | 基线 PPL | `delta = CE_distill − CE_base` | 95% CI |
|---|---|---|---|---|
| 42 | 6.808 | 7.204 | −0.056519 | [−0.058379, −0.054646] |
| 43 | 6.878 | 7.252 | −0.052985 | [−0.054759, −0.051140] |
| 44 | 6.660 | 7.121 | −0.066844 | [−0.068670, −0.064986] |
| **合并（3 seed 按块平均）** | **6.782（均值）** | **7.192（均值）** | **−0.058783** | **[−0.060096, −0.057336]** |

- 3 个 seed 的均值都 < 0，合并 CI 上界 < 0 → **confirmed**；
- 教师 `test` PPL **5.129**（仅报告，不参与判据）；
- dev 曲线（step 200→1000）6 条全部单调下降，固定 1000 步未见过拟合：
  基线末点 dev CE 1.9779 / 1.9806 / 1.9641，蒸馏末点 1.9218 / 1.9312 / 1.8999；
- 训练+评测总耗时（内核内脚本）**721.9 s**，单卡 T4，在 30 分钟预算内；
- 判定：**confirmed**（修正 KL 缩放/label shift、使用不重复语料并先通过有效教师门槛后，
  蒸馏在测试集上稳定优于同初始化/同批次/同步数的纯 CE 基线）。

### 证据

- `step29/results/e2_retest_v2.json`
- `step29/results/e2_retest_v2_teacher.json`
- `step29/results/e2_retest_v2_provenance.json`
- 历史负结果保留：`e2_retest.json`、`e2_retest_invalid_shift.json`、`distill.json`
