# #22 实现与测试审查（CPU 阶段）

> 状态：**Gate 3（实现与 CPU 测试审查）通过（2026-12-21）；Gate 4 T4 实验已完成（2026-12-21，verdict `partial`）。**  
> 结果与数据包见 `domain-adaptation-22-results.md`；依据：`domain-adaptation-22-preregistration.md`（FROZEN 2026-12-21）及 metrics / experiment-matrix / data-contract。

## 1. 审查范围

| 文件 | 作用 |
|---|---|
| `step29/domain_adapt22.py` | 冻结基座 + LoRA（W_q/W_k/W_v）、ON/OFF 开关、训练、阶段门禁、指标汇总、adapter checkpoint |
| `step29/verify_domain_adaptation22.py` | 从原始 blocks + #21b 基线 blocks 重算指标并核对冻结 data/base/teacher/baseline SHA、provenance、指纹 |
| `step29/domain_adapt22_kernel.py` | 未来 Kaggle T4 运行入口：按 P1→P2→P3→P4 编排（**未运行**；要求冻结 checkpoint 数据集挂载） |
| `tests/test_step29_domain_adapt22.py` | 9 项 CPU 测试（全部通过；含归档 #22 数据包重算） |

## 2. Gate 3 阻塞项修复对照

| 原阻塞项 | 修复 | 验证 |
|---|---|---|
| P1/P2/P3 编排与 P2 容量诊断未实现 | `domain_adapt22.py` 增加 `--stage {P1,P2,P3}` 与冻结 seeds 校验；P1/P2 仅输出 `diagnostic_only`（`final_verdict_applicable=false`），不产生最终 verdict；P3 固定 seeds 42/43/44 输出最终 verdict。`domain_adapt22_kernel.py` 按 P1（失败即停）→ P2（r2/a4、r8/a16 两个 seed42 诊断，记录但不改主配置/verdict）→ P3（3 seeds）→ P4（重算校验）执行，并写 `domain_adapt22_p1.json`、`domain_adapt22_p2_summary.json`、`domain_adapt22_p2_*.json` 等 | `test_stage_gates_and_p2_configs_are_frozen`、`test_kernel_imports_os_and_orchestrates_p1_p2_p3`、`test_main_p1_and_p3_smoke_contract`（CPU 主流程 P1/P2/P3 smoke） |
| Kernel 缺 `import os`（`find_repo`/`find_checkpoint` 使用 `os.path.getmtime`） | 已补 `import os` | kernel 源码编译 + 静态测试通过 |
| 结果 JSON 缺 `data_sha256`、`manipulation.adapter_off_equals_base`、Benefit `gap_adapter` CI / `gap_reduction`、Retention 命名不一致 | 主流程计算 8 个数据文件 SHA256 并写入顶层 `data_sha256`；`manipulation.adapter_off_equals_base` 明确写入；Benefit 增加 `gap_adapter_ci95`、`gap_adapter_per_seed`、`gap_reduction`；Retention 同时写 `delta_adapter_vs_base` 与兼容别名 `delta_replay_vs_base`；`ppl` 增加 `base_off` 别名 | CPU P1/P2/P3 smoke 断言 + verifier 重算核对 |
| Gate 未复用三 seed 归档结果（P1 seed42 只检查 seed42 gate） | `_load_baseline_gate` 固定使用 `GATE_SEEDS=(42,43,44)` 从 #21b blocks 重算/复用完整 gate；所有 stage 均记录完整 `gate_reference` | CPU smoke 断言 gate seeds 为 42/43/44 且 passed；verifier 严格模式核对 ΔCE −0.346687、CI [−0.349784,−0.343527]、3125 块 |
| verifier 未核对冻结 data/base/teacher SHA 常量 | `verify_domain_adaptation22.py` 严格模式核对 8 个 data SHA、3 个 base SHA/bytes、teacher SHA/bytes、baseline blocks SHA、gate 数值、provenance SHA；支持 P1/P2 诊断结果校验（不把诊断 verdict 当最终结论） | CPU smoke：合成包 `check_frozen_inputs=False` 通过、`True` 拒绝并报 `frozen.*`；归档重算测试待 GPU 产物 |
| LoRA init RNG 未记录 | `lora` 配置记录 `init_rng="torch.manual_seed(seed) before inject_lora"`、`A_init`、`B_init` | CPU smoke 断言 `lora.init_rng` 非空 |
| 真实冻结 checkpoint 未验证 | 从 Kaggle 输出 `waynechun/torch-ai-tutor-domain-replay` 拉取真实 `general_base/seed{42,43,44}.pt` 与 `teacher/seed42_best.pt`：3 个 base 均 2,173,373 B、SHA 全部匹配；teacher 118,774,417 B、SHA 匹配；CPU 加载 base（508,544 参数，vocab 1088）与 teacher（9,859,968 参数）成功；真实 base 注入 LoRA 后 5,120 trainable / 513,664 total（≈0.997%），基座哈希不变、OFF forward 正常 | 本地 SHA/加载/参数计数验证（checkpoint 不提交 git） |
| 文档 vocab 1076 笔误 | data contract/prereg 已标注勘误：实际 tokenizer len=1088，对应基座 508,544 参数；不改变任何冻结 SHA/输入/阈值 | 与真实 base/teacher config（vocab_size=1088）及 #21 `student_params=508,544` 一致 |

## 3. 逐项检查结果

| 门禁项 | 检查方式 | 结果 |
|---|---|---|
| 基座全部冻结 | `freeze_non_lora` + `named_parameters` 检查；`base_state_sha256` 训练前后比较 | ✅ 仅 `lora_*` requires_grad；基座 SHA 不变 |
| 梯度隔离 | 反向传播后检查非 LoRA 参数 `grad is None`；优化器只接收 trainable LoRA 参数 | ✅ `only_lora_gradients=True`；CPU smoke `base_weight_drift=0` |
| LoRA 注入位置 | 每层 attention `W_q/W_k/W_v`（2 层 → 6 个模块）；B 零初始化 | ✅ 测试断言 replaced=6；ON 初始等价 OFF |
| Adapter ON/OFF | OFF 直接走 `base(x)`，不计算/不添加 LoRA 分支；ON=base+scale·B(A(x)) | ✅ `torch.equal(off, base_logits)`；修改 B 后 ON 改变而 OFF 不变 |
| 可训练参数量 | `count_parameters` | ✅ 真实 base：5,120 / 513,664（基座 508,544，约 0.997%） |
| 数据/基座/教师完整性 | kernel 校验 8 数据 SHA、3 base SHA、teacher SHA、baseline blocks SHA；脚本比对 OFF 与 #21b general_base 块 | ✅ 代码实现；真实 base/teacher SHA 已本地验证；CPU smoke OFF vs baseline 最大差 <1e-4；真实 #21 数据 8 文件在 GPU 运行阶段由 kernel 重新生成并比对 #21 provenance |
| 指标公式 | `summarize_adapt22` 纯函数测试 | ✅ confirmed/partial/refuted/not_confirmed/manipulation_failed 合成用例通过；Benefit/Retention/Interference/新增字段断言通过 |
| 阶段门禁 | `stage_passed` + CLI stage/seeds 校验 + kernel 编排 | ✅ P1/P2 仅诊断、P3 才产出最终 verdict；P1 失败停止；P2 异常照实记录不影响主 verdict |
| 原始 blocks / checkpoint | `blocks-out` 保存 adapter_off/on 四类数组；adapter checkpoint 保存 lora state + base SHA | ✅ CPU P1/P2/P3 smoke 生成 blocks.npz 与 checkpoint（临时目录，未归档） |
| 校验脚本 | `verify_domain_adaptation22.py` 对 CPU smoke 包运行 | ✅ 诊断包 `ok=True`（非严格）；严格模式拒绝合成输入；真实归档包待 GPU 产物 |
| 旧文件只读 | 未修改 #21b/#21c/#21d 及 E2 结果/代码 | ✅ 仅新增/修改 #22 文件 |
| 预注册一致性 | 阈值、seeds、lr、batch/seq、LoRA 配置、数据 SHA、base/teacher SHA 与冻结文档一致 | ✅ 主配置、P1/P2/P3 seeds、P2 两档 (2,4)/(8,16)（scale=2）、gate 三 seed 复用均一致 |

## 4. 测试与证据

- 新增/更新测试：`tests/test_step29_domain_adapt22.py` 共 9 项（全部通过，含归档主包严格重算）：
  - LoRA 注入/冻结/OFF=基座；梯度隔离与基座哈希；
  - summarize confirmed/partial/refuted/not_confirmed 与新增字段；
  - 阶段门禁与 P2 配置冻结；kernel `import os` 与 P1/P2/P3 编排静态检查；
  - CPU 主流程 P1/P2/P3 smoke 契约（含 `data_sha256`、`adapter_off_equals_base`、`init_rng`、`gap_adapter_ci95`、`gap_reduction`、`delta_replay_vs_base`、三 seed gate、诊断不产生最终 verdict）；
  - CPU 训练 smoke；归档重算 skipif。
- 全量 pytest：归档 #22 时 **661 passed, 0 skipped**；2026-12-22 加入可选 ONNX 导出测试后 **662 passed, 0 skipped**（归档 #22 主包重算通过；无 skip）。
- 真实冻结 checkpoint 本地验证（拉取自 #21b Kaggle 输出，不提交 git）：
  - base seed42/43/44：2,173,373 B，SHA256 与 data contract 全部一致；
  - teacher seed42_best：118,774,417 B，SHA256 `d9cd371c…` 一致，9,859,968 参数；
  - 真实 base 注入 LoRA：5,120 trainable / 513,664 total，基座哈希不变、OFF forward 正常。
- CPU smoke（合成小数据、1 步、seq8）：
  - P1 `diagnostic_only`、`final_verdict_applicable=false`、`stage_passed(P1)=True`；
  - P2 r2/a4 `diagnostic_only`、scale=2、`stage_passed(P2)=True`；
  - P3 3 seeds `final_verdict_applicable=true`、`stage_passed(P3)=True`；
  - 非严格 verifier 对诊断包 `ok=True`；严格模式拒绝合成输入。

## 5. Gate 4 运行与结果（2026-12-21）

1. **GPU 运行已完成**：Kaggle T4（kernel `waynechun/torch-ai-tutor-domain-adapt22` version 2，commit `703e048`），
   平台 PyTorch 2.11.0+cu130 / CUDA 13.0；P1→P2→P3→P4 全部完成；日志运行耗时约 803s（含数据准备，≤30 分钟预算）；
2. **首次尝试记录**：version 1 在 P1 第一步因新建 LoRA 模块在 CPU、基座在 CUDA 而 device mismatch 失败
   （非实验结果）；已修复为 LoRA 权重跟随基座 device/dtype（`703e048`）并重新运行 version 2；
3. **冻结输入校验**：8 个数据文件 SHA、3 个 base SHA、teacher SHA、#21b baseline blocks SHA 全部匹配；
   真实数据生成于 GPU 运行阶段并由 kernel 校验；
4. **操纵检查**：基座权重漂移 0、仅 LoRA 梯度、OFF==基座（logits 差 0.0）、OFF vs #21b general_base
   归档块最大差 0.0、可训练参数 5,120/513,664；全部通过；
5. **结果（verdict `partial`）**：
   - Benefit 通过：general `adapter_ON − domain_kd` ΔCE −0.233988 CI [−0.245108,−0.222385]；
     gap_adapter 0.167331 CI [0.164591,0.170009]，gap_domain 0.401319，Benefit 58.3%；
   - Retention 未通过：domain `adapter_ON − domain_base` ΔCE +0.326603 CI [0.321835,0.331381]，
     retention ratio −4.795760（方向相反）；
   - Interference_general：+0.167331 CI [0.164591,0.170009] → `positive_interference`；
     Domain effect：−0.068718 CI [−0.070732,−0.066701]；
   - P2 容量诊断（seed42）：r2/a4 Benefit 63.8% / Retention Δ +0.3571；r8/a16 Benefit 54.7% /
     Retention Δ +0.3091；均未改变主配置/verdict；
6. **P4 归档与校验**：主结果、blocks、provenance、manifest、P1/P2 诊断文件、P4 verification 归档
   `step29/results/domain_adapt22*`；本地 `verify_domain_adaptation22.py --check-fingerprints`
   返回 `ok=true, errors=[]`；P4 verification `ok=true`；adapter checkpoints 留在 Kaggle 输出，
   SHA 记录在 manifest/provenance（不提交 git）。

## 6. 审查结论

**Gate 3 通过（CPU 实现与测试审查）+ Gate 4 完成（T4 运行、verdict `partial`）**；
完整可验证数据包已归档并通过重算校验。#22 未突破 #21 权衡，不追加 seeds/调参、不修改冻结阈值；
后续若继续需新预注册。详见 `domain-adaptation-22-results.md`。
