# #22 实现与测试审查（CPU 阶段）

> 状态：**实现审查通过（CPU）——尚未启动 GPU、尚未生成 #22 实验数据。**  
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
| 可训练参数量 | `count_parameters` | ✅ CPU smoke（vocab 1114）5120/516992；目标 vocab 1076 基座为 5120/508544（约 1.01%） |
| 数据/基座/教师完整性 | kernel 校验 8 个数据 SHA、3 个 base SHA、teacher SHA、baseline blocks SHA；脚本比对 OFF 与 #21b general_base 块 | ✅ 代码已实现；CPU smoke 中 OFF vs baseline 最大差 4.77e-07 < 1e-4 |
| 指标公式 | `summarize_adapt22` 纯函数测试 | ✅ confirmed / partial / refuted / not_confirmed / manipulation_failed 合成用例通过；Benefit/Retention/Interference 数值断言通过 |
| 原始 blocks / checkpoint | `blocks-out` 保存 adapter_off/on 四类数组；adapter checkpoint 保存 lora state + base SHA | ✅ 代码已实现；CPU smoke 生成 blocks.npz 与 checkpoint |
| 校验脚本 | `verify_domain_adaptation22.py` 对 CPU smoke 包运行 | ✅ `errors=[]`；归档重算测试在 GPU 产物生成前 skip |
| 旧文件只读 | 未修改 #21b/#21c/#21d 及 E2 结果/代码 | ✅ 仅新增 #22 文件 |
| 预注册一致性 | 阈值、seeds、lr、batch/seq、LoRA 配置、数据 SHA、base/teacher SHA 与冻结文档一致 | ✅ 一致；实现细节：LoRA 初始化 RNG 使用同一 seed（已记录在结果配置中） |

## 3. 测试与 smoke 证据

- 新增测试：`tests/test_step29_domain_adapt22.py`（6 项：LoRA 注入/冻结/OFF=基座、梯度隔离与基座哈希、
  summarize confirmed/partial/refuted/not_confirmed、CPU 训练 smoke、归档重算 skipif）；
- 全量 pytest：**657 passed, 1 skipped**（skip 为待 GPU 归档产物的重算测试）；
- CPU 主流程 smoke（临时目录、1 seed、2 步、seq16、小数据）：
  - `manipulation`: `base_weight_drift=0`、`base_sha_before_after_equal=true`、
    `trainable_params=5120`、`only_lora_gradients=true`、`adapter_off_max_logit_diff=0.0`、
    `adapter_off_vs_baseline_max_abs_diff=4.77e-07`；
  - `verify_domain_adaptation22.py` 返回 `errors=[]`。

## 4. 尚未完成 / GPU 授权前置条件

1. **GPU 实验未授权/未运行**：本轮没有启动任何 GPU 任务；`tests/test_step29_domain_adapt22.py`
   的归档重算测试仍为 skip；
2. **冻结 checkpoint 数据集尚未上传**：`domain_adapt22_kernel.py` 需要 Kaggle 输入中提供
   `adapt22_checkpoints/general_base/seed{42,43,44}.pt` 与
   `adapt22_checkpoints/teacher/seed42_best.pt`（SHA 已在 data contract/kernel 中硬编码校验）；
   GPU 授权前必须先打包这些冻结权重为数据集并核对 SHA；
3. **GPU 运行门禁**：需另行确认授权后，才推送 `torch-ai-tutor-domain-adapt22` 内核并运行
   P1→P2→P3→P4（当前仅完成实现与 CPU 审查）。

## 5. 审查结论

**实现与 CPU 测试审查通过（Gate 3）**；但 Gate 4（GPU 实验授权）尚未通过，#22 结果仍为空。
不得把 CPU smoke 当作实验结果，也不得在未授权情况下启动 GPU。
