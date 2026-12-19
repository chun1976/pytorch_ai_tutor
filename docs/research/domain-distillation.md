# #21 领域蒸馏预注册：IMDb 影评 + 有效教师门槛 + 3-seed 配对

> 在跑实验**之前**写死数据、教师门槛、学生臂、判据与停止规则；跑完只填结果，不改判据。
> 范围：非参数化蒸馏（不改模型权重之外的在线学习）；旧 E1 领域续训与 E2 通用蒸馏结果只读保留。

## 1. 目标与假设

在 `step29/` 验证领域蒸馏：

- **H1（领域蒸馏收益）**：在同领域（IMDb 影评）训练中，蒸馏学生（有效教师软标签 KD）在留出领域
  `test` 上 CE 低于同规模/同初始化/同步数的纯 CE 基线学生；
- **H2（领域专用优于通用）**：领域蒸馏学生在同一领域 `test` 上 CE 低于同规模、同预算但在通用
  语料（WikiText-103）上纯 CE 训练的通用基线学生；
- 额外报告通用 `test` 上的灾难性遗忘/ trade-off 诊断，不设一票否决门槛。

## 2. 数据与共享 tokenizer

### 2.1 领域语料（IMDb）

- 来源：`stanfordnlp/imdb`（HF `datasets`；尝试 config `plain_text`，回退默认 config）。
- 清洗每条评论：将 `<br />`（大小写/空白变体）替换为空格；折叠所有空白为单空格；去首尾空白；
  空文本丢弃。以整条评论作为一个文档（写入时一行一条）。
- 全局去重：按清洗后的评论文本去重（保留首次出现），确保任意 split 间无相同评论。
- 切分（seed=42）：
  1. 清洗并去重后的 IMDb `train` 评论用 `random.Random(42).shuffle` 打乱；
  2. 先取 `dev` 直到累计字符（`len(text)+1`）达到 `dev_chars = 400,000` 目标；
  3. 剩余评论按顺序取 `train` 直到 `train_chars = 8,800,000` 目标；
  4. 官方 `test` 评论（已排除 train 重复）按顺序取 `test` 直到 `test_chars = 400,000` 目标；
  5. 不足判定：任一 split 实际字符 `< 目标 × 0.95` 则数据准备失败退出；
  6. 记录三者的 `chars/lines`、目标与实际值、两两 `overlap_lines=0`。

### 2.2 通用语料（WikiText-103）

- 复用 `step18/build_corpus.py --source hf --hf-config wikitext-103-raw-v1 --chars 8800000
  --dev-chars 400000 --test-chars 400000 --seed 42`（`Salesforce/wikitext` 仓库）。
- 记录 `corpus_stats.json`、`overlap_lines=0`、各文件 SHA256。

### 2.3 共享 char-level tokenizer

- 只将 `domain train.txt` 与 `general train.txt` 拼接为一个训练文本（不含 dev/test），用
  `step12/tokenizer.py --mode char --vocab-size 1024` 训练；
- 教师与全部学生臂共用该 tokenizer；`load_ids` 每条文档加 `<bos>/<eos>`；
- 数据集/语料下载失败或字符预算不足时记录错误并退出，不缩预算、不换数据、不伪造结果。

## 3. 模型、训练与执行顺序

固定单次运行、单卡 Kaggle T4、训练预算 ≤30 分钟；**`domain test` 在 `dev` 门槛通过前不读取不评测**。

1. 准备数据、共享 tokenizer、SHA256/stats；
2. 训练 `domain_base` 3 seeds（42/43/44）：
   - 学生 0.51M（`distill.build_student`：d128/2 层/GQA/ffn 352），1000 步、batch 8、seq 128、
     lr 3e-4、AdamW、clip 1.0；`domain train` 纯 CE；
   - 每 200 步在 `domain dev` 记录 CE 曲线（仅诊断）；
3. 训练领域教师：
   - `small`（d384/6 层/GQA/ffn 1024，约 9.86M），`domain train` 1200 步、batch 16、seq 256、
     lr 3e-4、seed 42；`step12/train_pretrain.py` 的 `val.txt = domain dev`，按 `domain dev`
     loss 选 `best.pt`；
4. **有效教师门槛（domain dev）**：
   - `ce_teacher(b)` 对 `mean_s ce_domain_base_s(b)`，逐块配对差
     `delta(b)=teacher-base_mean`；2000 次 bootstrap（seed=42）；
   - 条件：`mean(delta)<0` 且 95% CI 上界 `<0`；失败写 `verdict="manipulation_failed"` 并停止，
     不读取/评测 `domain test`，不训练 `domain_kd` / `general_base`；
5. 门槛通过后读取并评测 `domain test`，训练另外两臂：
   - `domain_kd`：同 `domain_base` 学生配置，加 KD 软标签
     `loss=α·CE+(1−α)·T²·KL(student/T || teacher/T)`，`α=0.5, T=2`，逐 token 平均 KL，
     教师 `eval()`+`no_grad()`；3 seeds；
   - `general_base`：同学生配置，`general train` 纯 CE，3 seeds（`general dev` 仅记录曲线）；
6. evaluate：在 `domain test` 上评测 `domain_kd/domain_base/general_base`（与教师仅 PPL 诊断）；
   在 `general test` 上评测 `general_base/domain_base/domain_kd/teacher` 作回归诊断；
7. 写结果 JSON + provenance（代码指纹、数据 SHA256、corpus stats、配置）。

## 4. 评测与判据

- 块：连续 129 token 窗口、stride 128（目标 token 不重叠），完整块全量评测；每块 CE = 128 个
  目标 token 平均 CE；PPL = `exp(mean(CE))`（仅报告）；统计用块级 CE。
- 所有模型 `eval()`、`torch.no_grad()`；bootstrap 2000 次，取 2.5%/97.5% 分位（seed=42）。
- **H1**：逐 seed `delta_b = ce_domain_kd − ce_domain_base`；按块对 3 seeds 平均得 `d(b)`；
  合并均值/CI；**H2**：逐 seed `delta_b = ce_domain_kd − ce_general_base`（同 seed 对齐），同样计算。
- 每个假设：
  - `confirmed`：`ci_high < 0` 且 3 个 seed 的 `mean_b delta_s(b)` 都 `< 0`；
  - `refuted`：`ci_low > 0`；
  - 否则 `inconclusive`。
- **顶层 verdict**：
  - gate 失败 → `manipulation_failed`；
  - gate 通过且 H1、H2 均 `confirmed` → `confirmed`；
  - 其余 → `not_confirmed`（分别保留 H1/H2 的完整判定）。
- **general test 诊断**：报告各臂 PPL，以及
  `domain_kd − general_base`、`domain_base − general_base` 的均值/95% CI（按块平均），不做门禁。

## 5. 停止条件与产物

- 单次运行；不追加 seeds/题目、不改 `α/T`、不按 `test` 结果调参；
- 数据/下载失败：记录原因并退出，不写伪结果；
- 门槛失败：写 `manipulation_failed` 并停止；
- 产物：
  - 代码：`step29/domain_corpus.py`、`step29/domain_distill.py`、测试 `tests/test_step29_domain.py`
  - 预注册：本文件；
  - 结果：`step29/results/domain_distill.json`、`domain_distill_teacher.json`、
    `domain_distill_provenance.json`；
  - 文档：`RESEARCH_LOG.md`、`GLOSSARY.md`（领域蒸馏）、`step29/README.md`、
    `roadmap-matrix.md`、`step24/README.md`、`curriculum-design.md`、`todo.md`、看板/速查。

## 6. 已知局限（事先声明）

- IMDb 影评与 WikiText 通用语料领域差异大；char-level 小模型和 1000/1200 步预算只支持本规模结论；
- 只测 `α=0.5, T=2` 一组 KD 超参；H2 对照是通用 CE 学生，不是通用教师蒸馏；
- 不包含指令蒸馏、SFT/对齐、模型权重在线更新或发布管线；
- IMDb 清洗/切分与 400k 块数依赖实际下载数据；若预算不足按停止条件失败退出；
- 非重叠块 bootstrap 假设块间近似可交换，相邻文本相关性可能使 CI 略乐观。

---

## 结果（跑完后填写）

待运行。
