# #22 实现与测试审查（CPU 阶段）

> 状态：**核心实现与 CPU 测试通过；Gate 3 未完全通过（P1/P2/P3 阶段编排与 P2 Rank/Alpha 控制未实现）——尚未启动 GPU。**  
> 依据：`domain-adaptation-22-preregistration.md`（FROZEN 2026-12-21）及 metrics / matrix / data-contract。

## 1. 审查范围

| 文件 | 作用 |
|---|---|
| `step29/domain_adapt22.py` | 冻结基座 + LoRA（W_q/W_k/W_v）、ON/OFF 开关、训练、指标汇总、adapter checkpoint |
| `step29/verify_domain_adaptation22.py` | 从原始 blocks + #21b 基线 blocks 重算 Benefit/Retention/Interference/PPL/verdict 并核对 SHA |
| `step29/domain_adapt22_kernel.py` | 未来 Kaggle T4 运行入口（**未运行**；要求冻结 checkpoint 数据集挂载） |
| `tests/test_step29_domain_adapt22.py` | 6 项 CPU 测试（5 通过 + 1 项归档重算测试待 GPU 产物） |

## 2. 逐项检查结果

| 门禁项 | 检查方式 | 结果 |
|---|---|---|
| 基座全部冻结 | `freeze_non_lora` + `named_parameters` 检查；`base_state_sha256` 训练前后比较 | ✅ 测试通过；仅 `lora_*` requires_grad；基座 SHA 不变 |
| 梯度隔离 | 反向传播后检查非 LoRA 参数 `grad is None`；优化器只接收 trainable LoRA 参数 | ✅ `only_lora_gradients=True`；CPU smoke 结果 `base_weight_drift=0` |
| LoRA 注入位置 | 每层 attention `W_q/W_k/W_v`（2 层 → 6 个模块）；B 零初始化 | ✅ 测试断言 replaced=6；ON 初始等价 OFF |
| Adapter ON/OFF | OFF 直接走 `base(x)`，不计算/不添加 LoRA 分支；ON=base+scale·B(A(x)) | ✅ 测试 `torch.equal(off, base_logits)`；修改 B 后 ON 改变而 OFF 不变 |
| 可训练参数量 | `count_parameters` | ✅ CPU smoke（vocab 1114）5120/516992；目标 #21 tokenizer 实测 vocab=1088，基座 508,544、LoRA 5,120、总计 513,664（trainable_ratio≈0.997%）。**勘误**：原 data contract 文本写 `vocab 1076` 与实测 tokenizer len/SHA 不一致（1088 才对应 508,544 参数）；已在 data contract/prereg 标注勘误，不改变冻结 SHA/输入/阈值 |
| 数据/基座/教师完整性 | kernel 校验 8 个数据 SHA、3 个 base SHA、teacher SHA、baseline blocks SHA；脚本比对 OFF 与 #21b general_base 块 | ✅ 代码已实现；CPU smoke 中 OFF vs baseline 最大差 4.77e-07 < 1e-4 |
| 指标公式 | `summarize_adapt22` 纯函数测试 | ✅ confirmed / partial / refuted / not_confirmed / manipulation_failed 合成用例通过；Benefit/Retention/Interference 数值断言通过 |
| 原始 blocks / checkpoint | `blocks-out` 保存 adapter_off/on 四类数组；adapter checkpoint 保存 lora state + base SHA | ✅ 代码已实现；CPU smoke 生成 blocks.npz 与 checkpoint（临时目录，未归档） |
| 校验脚本 | `verify_domain_adaptation22.py` 对 CPU smoke 包运行 | ✅ `errors=[]`（无 provenance 校验路径；真实 provenance/SHA/归档重算待 GPU 产物） |
| 旧文件只读 | 未修改 #21b/#21c/#21d 及 E2 结果/代码 | ✅ 仅新增 #22 文件 |
| 预注册一致性 | 阈值、seeds、lr、batch/seq、LoRA 配置、数据 SHA、base/teacher SHA 与冻结文档一致 | ⚠️ 主配置一致；但 `domain_adapt22_kernel.py` 只调用主配置 `--seeds 42 43 44`，未实现冻结矩阵的 P1(seed42 门禁) / P2(r=2,a=4; r=8,a=16 诊断) / P3(3 seeds) 编排与 P2 汇总；`domain_adapt22.py` 本身支持 `--lora-rank/--lora-alpha/--seeds` 但无阶段门禁；单 seed 运行时仍会产出最终 verdict，违反 P1/P2 仅诊断不参与主结论 |
| LoRA 初始化 RNG | 代码在 inject 前调用 `torch.manual_seed(seed)` | ⚠️ 代码已固定可复现，但结果 JSON 的 `lora` 配置尚未单独记录 `init_rng` 字段（审查文案已修正） |
| 真实冻结 checkpoint 完整性 | kernel 硬编码校验 8 数据 SHA、3 base SHA、teacher SHA、baseline blocks SHA | ⚠️ 代码已写但**未实际执行**；冻结 checkpoint 数据集尚未上传；CPU smoke 用的是临时合成 base/baseline，不是真实 #21b checkpoint |
| Kernel 可运行性 | 静态检查 `domain_adapt22_kernel.py` | ❌ **缺少 `import os`**，但 `find_repo`/`find_checkpoint` 使用 `os.path.getmtime` → 运行即 `NameError`；GPU 前必须修复 |
| 结果契约字段 | 对照 `domain-adaptation-22-data-contract.md` §4.2 / `-metrics.md` §3、§7 | ⚠️ 缺少顶层 `data_sha256`；`manipulation` 缺少 `adapter_off_equals_base` 布尔字段；`benefit` 缺少 `gap_adapter` 的逐块均值/CI 与 `gap_reduction` 字段；`retention` 使用 `delta_adapter_vs_base` 而 metrics 文本写 `delta_replay_vs_base`（命名不一致，需记录口径或别名） |
| Gate 复用 | `_load_baseline_gate(..., args.seeds)` | ⚠️ 仅用当前 `--seeds` 重算 gate；P1 单 seed 42 时只检查 seed42 gate，未复用/核对 #21b 三 seed 归档 gate 结果（ΔCE −0.346687 CI [−0.349784,−0.343527]） |
| 验证脚本覆盖 | `verify_domain_adaptation22.py` | ⚠️ 能重算指标与核对 blocks SHA/provenance，但未把 `data_sha256`/base/teacher SHA 与冻结常量比对（只信 provenance 的 `data_match`），也未检查 `adapter_off_equals_base` 字段 |

## 3. 测试与 smoke 证据

- 新增测试：`tests/test_step29_domain_adapt22.py`（6 项：LoRA 注入/冻结/OFF=基座、梯度隔离与基座哈希、
  summarize confirmed/partial/refuted/not_confirmed、CPU 训练 smoke、归档重算 skipif）；
- 全量 pytest：**657 passed, 1 skipped**（skip 为待 GPU 归档产物的重算测试）；
- CPU 主流程 smoke（临时目录、1 seed、2 步、seq16、小数据）：
  - `manipulation`: `base_weight_drift=0`、`base_sha_before_after_equal=true`、
    `trainable_params=5120`、`only_lora_gradients=true`、`adapter_off_max_logit_diff=0.0`、
    `adapter_off_vs_baseline_max_abs_diff=4.77e-07`；
  - `verify_domain_adaptation22.py` 返回 `errors=[]`。

## 4. 尚未完成 / Gate 3 阻塞项

1. **P1/P2/P3 编排与 P2 容量控制未实现**（与冻结 `domain-adaptation-22-experiment-matrix.md` 不一致）：
   - 当前 `domain_adapt22_kernel.py` 直接运行主配置 seeds 42/43/44；
   - 缺少 P1（seed42 先跑并检查 manipulation，失败即停；仅诊断，不产出最终 H2 verdict）；
   - 缺少 P2（P1 通过后 r=2/α=4 与 r=8/α=16 的 seed42 容量诊断及汇总，不改变主配置/verdict）；
   - 缺少 P1/P2/P3/P4 的阶段 gate 与结果分层归档；
2. **Kernel 无法运行**：`domain_adapt22_kernel.py` 缺少 `import os`，但 `find_repo`/`find_checkpoint`
   使用 `os.path.getmtime`；修复前任何 GPU 运行都会立即 `NameError`；
3. **结果/验证契约缺口**：
   - 结果 JSON 缺顶层 `data_sha256`、`manipulation.adapter_off_equals_base`；
   - Benefit 缺 `gap_adapter` 逐块均值/CI 与 `gap_reduction`；
   - `retention.delta_adapter_vs_base` 与 metrics 文本 `delta_replay_vs_base` 命名不一致需统一/加别名；
   - gate 复用应固定核对 #21b 三 seed 归档 gate，而不是随 `--seeds` 重算（P1 seed42 只查 seed42）；
   - verifier 未核对冻结的 data/base/teacher SHA 常量；
4. **LoRA init RNG 记录**：代码用 `torch.manual_seed(seed)`，但结果 JSON `lora` 字段尚未记录该信息，
   需在实现补全时加入 `init_rng`；
5. **文档勘误（已补注）**：原 data contract/prereg 写 `vocab 1076`，但 #21 tokenizer 实测 len=1088
   （对应基座 508,544 参数，与 #21 `student_params` 一致）；已在两处标注勘误，不改变 SHA/输入/阈值；
6. **GPU 实验未授权/未运行**：本轮没有启动任何 GPU 任务；归档重算测试仍为 skip；
7. **冻结 checkpoint 数据集尚未上传**：`domain_adapt22_kernel.py` 需要 Kaggle 输入中提供
   `adapt22_checkpoints/general_base/seed{42,43,44}.pt` 与
   `adapt22_checkpoints/teacher/seed42_best.pt`（SHA 已在 data contract/kernel 中硬编码校验）；
   GPU 授权前必须先打包这些冻结权重为数据集并核对 SHA；
8. **真实数据包验证未执行**：provenance/SHA/归档重算只有代码与合成 smoke，未对真实 #21b
   checkpoint/数据运行。

## 5. 审查结论

**Gate 3 未完全通过**：核心 LoRA 机制实现与 CPU 单元/合成 smoke 通过，但冻结矩阵要求的
P1/P2/P3 编排与 P2 容量控制尚未实现，kernel 存在 `import os` 缺失的阻断性错误，结果契约字段
与真实冻结 checkpoint 数据包尚未补齐/验证；不得启动 GPU。
修复上述阻塞项并重新审查后，才可申请 Gate 4（GPU 实验授权）。
