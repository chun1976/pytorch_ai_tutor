# #22 数据与产物契约（协议澄清稿）

> 状态：**FROZEN（2026-12-21 冻结）——未实现、未跑 GPU（冻结后进入实现与测试审查）。**  
> 所有哈希为必须校验的冻结输入；不一致时停止并记录 `integrity_failed`，不替换数据/权重。

## 1. 数据文件（与 #21/#21b/#21c/#21d 完全相同）

| 逻辑文件 | SHA256（来自 #21 provenance） |
|---|---|
| `domain/train.txt` | `98d1bdce460bd645f4b548156e3cf648cf095caa80c0d09edfdebf289b8eb16c` |
| `domain/dev.txt` | `fde7a5022187a083b2955765d3ad8d1b8f3677072aa72fd6ef173580cb23c070` |
| `domain/test.txt` | `2b6ddc44d632366e20bf867f99aea2be3735a1922c8d1b76786fd42b567489df` |
| `general/train.txt` | `25bc9abcb8c765e599efd0e82bc77d5296fc2d0ad2f7fdbe7a18adc99002b71f` |
| `general/dev.txt` | `96bdc533065bd5fc653f0beaf89d827599babbc47df2b08bd261ef8efd9e5f2a` |
| `general/test.txt` | `4e9abad4f4879eec5dcc87eb9c776672305a470e103fc903c5f6c60cc3af9320` |
| `tokenizer.json` | `9d58f0e00a308e61769a216ff572baae17f4c6fe45e058d539ba2e92e36193d5` |
| `shared_train.txt` | `81ef9f63cae8cf4b2509bbdf84b14cc22e9576adbcec38afb68dee3f5eb2d1ab` |

- 来源与切分规则见 `docs/research/domain-distillation.md`（IMDb + WikiText-103 三方切分，
  共享 char tokenizer 仅用两个 train 拼接训练）；
- 文件字符/行数见 `step29/results/domain_distill_provenance.json`；
- 训练只读 `domain/train.txt`；`domain/dev.txt` 仅用于曲线诊断；`domain/test.txt` 与
  `general/test.txt` 仅在训练完成/完整性检查后评测。

## 2. 冻结权重与基线数组

### 2.1 Base Model checkpoints（来自 #21b）

| 逻辑名 | Kaggle 输出路径（`waynechun/torch-ai-tutor-domain-replay`） | SHA256 | 大小 |
|---|---|---|---|
| seed42 base | `domain_replay_out/checkpoints/general_base/seed42.pt` | `1f59b382abd7622929d6ad5edefdaec77d5c9000e83e87a1c463c07663241295` | 2,173,373 B |
| seed43 base | `domain_replay_out/checkpoints/general_base/seed43.pt` | `d262da52875ff1b0d6b275797df8c0179619c9a1f95845b000fb4a6f2432ce57` | 2,173,373 B |
| seed44 base | `domain_replay_out/checkpoints/general_base/seed44.pt` | `c7eda5ef87ed1632285d6c99f740de5e5a60ab7963779870f0fd56ef738d1665` | 2,173,373 B |

- 基座配置：d128 / 2 层 / 4 heads / 2 kv heads / ffn 352 / vocab 1088 / max_seq_len 256，
  508,544 参数（step29 学生 GPT，tie_weights=True，RMSNorm）；
  （勘误 2026-12-21：原文误写 vocab 1076；#21 tokenizer SHA `9d58f0…` 实测 len=1088，
  与 #21 `student_params=508,544` 一致；不改变任何冻结 SHA/输入/阈值）
- 不在 git 中提交 `.pt`；实现/运行阶段通过 Kaggle 输出拉取并核对 SHA256；
- **不使用** #21c/#21d 的 general_base checkpoint（SHA 不同）。

### 2.2 领域教师 checkpoint（来自 #21b）

| 逻辑名 | Kaggle 输出路径 | SHA256 | 大小 |
|---|---|---|---|
| domain teacher | `domain_replay_out/checkpoints/teacher/seed42_best.pt` | `d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98` | 118,774,417 B |

- 教师配置：small 9,859,968 参数，1200 步，seed42，domain dev 选 best；
- 有效教师门槛沿用 #21b 归档 gate 数组（`gate/teacher/domain_dev`、
  `gate/domain_base/seed{42,43,44}/domain_dev`，ΔCE −0.346687 CI [−0.349784,−0.343527]）；
- 不重新训练教师。

### 2.3 基线原始块（来自 #21b，只读）

文件：`step29/results/domain_replay_blocks.npz`  
SHA256：`a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855`

评测用到的键：

- `test/domain_base/seed{42,43,44}/domain_test`（3,121 块）
- `test/domain_kd/seed{42,43,44}/domain_test`（3,121 块）
- `test/general_base/seed{42,43,44}/general_test`（3,136 块）
- gate 键：`gate/teacher/domain_dev`、`gate/domain_base/seed{42,43,44}/domain_dev`（3,125 块）

## 3. 训练输入契约

| 项 | 值 |
|---|---|
| Domain train | `domain/train.txt`（8,799,277 字符 / 6,788 行） |
| Tokenizer | `tokenizer.json`（char-level，vocab=1076，共享） |
| Batch / Seq | 8 / 128（`load_ids` 每条文档加 `<bos>/<eos>`） |
| Steps / Seeds | 1000 / 42,43,44 |
| Loss | `0.5*CE + 0.5*T²*token_mean_KL(student/T || teacher/T)`, T=2 |
| LoRA | target `W_q,W_k,W_v`；r=4, α=8, dropout=0.1；A Kaiming / B 零初始化 |
| Optimizer | AdamW on LoRA params only，lr=3e-4，wd=0.01，clip=1.0 |
| Dev curves | 每 200 步记录 domain dev + general dev CE（Adapter ON） |

## 4. 预期输出契约（未来实现必须满足）

### 4.1 原始 per-block CE `.npz`

计划文件名：`step29/results/domain_adapt22_blocks.npz`（键命名）：

- `test/adapter_off/seed{s}/domain_test`（3,121）
- `test/adapter_off/seed{s}/general_test`（3,136）
- `test/adapter_on/seed{s}/domain_test`（3,121）
- `test/adapter_on/seed{s}/general_test`（3,136）
- 可选 dev 键：`dev/adapter_on/seed{s}/domain_dev`、`dev/adapter_on/seed{s}/general_dev`（若实现保存）

要求：float64；每个数组长度与 #21b 对应块数一致；结果 JSON 必须能由 `.npz` + 基线数组重算；
`.npz` SHA256 写入 provenance。

### 4.2 汇总结果 JSON（计划 `step29/results/domain_adapt22.json`）

必须包含：
- `experiment`, `verdict`, `seeds`, `steps`, `batch_size`, `seq_len`, `lr`, `alpha`,
  `temperature`, LoRA config（rank/alpha/dropout/target_modules）；
- `base_checkpoints`（seed→SHA256/bytes）、`teacher_checkpoint`（SHA256/bytes）、`data_sha256`；
- `manipulation`: `base_weight_drift=0`、`trainable_params`、`trainable_ratio`、
  `only_lora_gradients`、`adapter_off_equals_base`；
- `benefit`、`retention`、`interference`、`ppl`、`dev_curves`；
- `checkpoints`（adapter checkpoints 路径/SHA256/bytes）、`blocks_file`（SHA/数组数）。

### 4.3 Provenance / Manifest / 验证

- `domain_adapt22_provenance.json`：代码指纹、repo version、数据 SHA、基座/教师 SHA、
  命令、全部产物 SHA；
- `domain_adapt22_manifest.json`：Python/PyTorch/CUDA/GPU、kernel slug、checkpoints 列表；
- 未来 `step29/verify_domain_adaptation22.py`：从 `.npz` 与基线块重算 Benefit/Retention/
  Interference/PPL/verdict，核对 JSON 与 SHA；实现审查通过后才允许运行。

## 5. 完整可验证数据包与失败码

- 输入不匹配（任一数据/基座/教师 SHA 不一致、OFF 与基座不一致）→ `integrity_failed`，停止；
- 冻结失败/非 LoRA 参数有梯度/基座权重变化 → `manipulation_failed`，停止；
- 所有产物带 SHA256；adapter checkpoints 保存到 Kaggle 输出（不提交 git）；
- 旧 #21b/#21c/#21d/E2 文件只读，不覆盖、不改写。
