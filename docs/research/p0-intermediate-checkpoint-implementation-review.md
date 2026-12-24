# P0-followup 实现与测试审查（CPU 阶段）

> **状态：Gate 3 通过（CPU 实现与 CPU 测试审查）——尚未启动 GPU、尚未生成 P0-followup 实验数据。**  
> 协议：`docs/research/p0-intermediate-checkpoint-preregistration.md`（FROZEN 2026-12-25）。  
> 后续需 Gate 4（GPU 实验授权）+ 上传三个冻结教师 checkpoint 数据集。

## 1. 审查范围

| 文件 | 作用 |
|---|---|
| `step29/domain_replay_p0.py` | 三配置 `replay_kd` 训练、保存 200/400/600/800/1000 checkpoint、双 dev 曲线、test per-block 评测、P0 判定（H_P0a/H_P0b/verdict） |
| `step29/verify_p0_intermediate.py` | 从原始 per-block `.npz` + 三个冻结基线 `.npz` 重算 gate/Pareto/双阈值/复现性/verdict，核对 SHA 与 provenance |
| `step29/domain_replay_p0_kernel.py` | 未来 Kaggle T4 单内核运行入口（**未运行**；校验数据/教师/基线 SHA、重建数据、保存 checkpoint、写 provenance/manifest、调用 verifier） |
| `tests/test_step29_p0_intermediate.py` | 9 项 CPU 测试（8 通过 + 1 项归档 GPU 产物重算 skip） |

## 2. 逐项检查结果

| 检查项 | 验证方式 | 结果 |
|---|---|---|
| 三档 Replay 调度冻结 | `is_replay_step` / `schedule_counts` 测试 | ✅ uniform20=200 general/800 domain；uniform10=100/900；late10=100/900，step500 非 replay、step505 replay |
| Checkpoint 步点 | `train_replay_p0` + CPU smoke | ✅ 保存 200/400/600/800/1000（默认）；CPU smoke 保存 [2,4] 文件并记录双 dev CE |
| 数据/教师/基线冻结 | `CONFIGS`/`EXPECTED_DATA_SHA` + kernel/verifier 校验 | ✅ 8 数据 SHA、3 教师 SHA、3 基线 blocks SHA 写入协议/代码；校验不匹配返回 `integrity_failed` |
| 教师 gate 复用 | `_load_baseline_file` 重算各配置 archived gate | ✅ gate 失败返回 `manipulation_failed`（不读 test） |
| H_P0a/H_P0b 判定 | `summarize_p0` 纯函数合成测试 | ✅ 支配、仅双阈值、仅单轴 partial、not_confirmed、gate/reproduction failed 均覆盖 |
| 最终点复现检查 | step1000 与归档 `replay_kd` 逐块比较 | ✅ `max_abs_diff ≤ 1e-3` 且 `max_mean_ce_delta ≤ 1e-3`；超限 `reproduction_failed` |
| 原始 blocks 与 checkpoint | CPU smoke + 结构检查 | ✅ `test/{config}/seed{s}/step{step}/{split}` 90 个数组（实现中）；checkpoint 文件保存并记录 SHA |
| 验证脚本 | `verify_p0_intermediate.py` 重算并与结果 JSON/基线/SHA 对比 | ✅ 已实现；归档重算测试在 GPU 产物生成前 skip |
| 旧文件只读 | 不修改 #21b/c/d/#22 代码与结果 | ✅ 仅新增 P0 文件与文档 |
| Kernel 可运行性 | 静态编译与测试检查 | ✅ `import os`、教师/基线 SHA 表、`verify_p0_intermediate.py` 调用存在；**尚未在 GPU 运行** |

## 3. 测试证据

- `tests/test_step29_p0_intermediate.py`：**8 passed, 1 skipped**（skip 为待 GPU 归档产物重算）
- 测试覆盖：调度计数、H_P0a/H_P0b/partial/not_confirmed、reproduction_failed/manipulation_failed、
  CPU 训练 smoke（双 dev 曲线）、checkpoint 文件保存/重载、kernel 静态检查、归档重算 skipif
- 只读校验：未修改历史 `domain_replay*.py` / `verify_replay.py` / #21b/c/d 结果。

## 4. 尚未完成 / Gate 4 前置

1. **GPU 未授权/未运行**：本轮未启动任何 GPU；归档重算测试仍为 skip；无 P0-followup 结果；
2. **冻结教师数据集未上传**：`uniform10` 教师 SHA `6e2d64e6…`、`late10` 教师 SHA `d4c72a27…`
   需从对应 Kaggle 输出拉取（`uniform20` 教师 SHA `d9cd371c…`），打包为
   `/kaggle/input/**/p0_teachers/{uniform20,uniform10,late10}/seed42_best.pt` 并 SHA 校验；
3. **基线 blocks**：仓库已有 3 个冻结 `.npz`，kernel 启动时校验 SHA；
4. **授权后运行**：Kaggle T4 单卡单内核一次（预算 ≤30 分钟），运行 P0 脚本 → 写 provenance/manifest →
   verifier 重算；结果归档 `step29/results/p0_intermediate*` 并同步文档。

## 5. 审查结论

**Gate 3 通过（CPU 实现与测试审查）**；Gate 4（GPU 实验）尚未授权。  
不得把 CPU smoke 当作实验结果；启动 GPU 前需确认教师数据集打包与 SHA 校验。
