# #22 参数隔离领域适配：实验结果

> **状态：协议 FROZEN（2026-12-21）+ Gate 3 通过 + Gate 4 T4 实验完成（2026-12-21）。**  
> **顶层 verdict：`partial`**（Benefit 通过，Retention 未通过；H3 正向行为干扰显著）。  
> 协议与判据见 `domain-adaptation-22-preregistration.md`、`-metrics.md`、`-experiment-matrix.md`、`-data-contract.md`；不得修改冻结阈值。

## 1. 运行与合规

| 项 | 值 |
|---|---|
| Kaggle kernel | `waynechun/torch-ai-tutor-domain-adapt22`（version 2，成功运行） |
| 平台 | Kaggle 单卡 Tesla T4；PyTorch 2.11.0+cu130；CUDA 13.0；Python 3.13.16 |
| 代码版本 | commit `703e048`（Gate 3 审查通过；修复 LoRA device/dtype 放置 bug） |
| 冻结输入 | #21b base `general_base/seed{42,43,44}.pt`（SHA 全匹配）；#21b teacher `teacher/seed42_best.pt`（SHA 匹配）；#21 同源 8 个数据文件 SHA 全匹配；#21b 归档 blocks SHA 匹配 |
| 主配置 | W_q/W_k/W_v LoRA；r=4, α=8 (scale 2), dropout 0.1；A Kaiming / B 零初始化；基座全冻结；`0.5*CE + 0.5*T²*KL`，T=2；AdamW lr=3e-4 wd=0.01 clip=1.0；1000 steps / batch 8 / seq 128；seeds 42/43/44 |
| 预算 | kernel 日志运行耗时约 803s（约 13.4 分钟，含数据准备与 P1/P2/P3）；满足 ≤30 分钟预算；无额外 seeds/调参 |
| 首次尝试（非实验结果） | version 1 在 P1 第一步失败：新建 LoRA 模块位于 CPU 而基座在 CUDA（device mismatch）；修复为放到基座权重相同 device/dtype（`703e048`）后重新推送 version 2 成功 |

## 2. 操纵检查（P1/P3 主配置）

| 检查 | 结果 |
|---|---|
| 基座权重漂移 | 0；训练前后基座参数/缓冲 SHA256 一致 |
| 可训练参数 | 5,120 / 513,664（约 0.997%）；基座 508,544 |
| 梯度隔离 | `only_lora_gradients=true`（非 LoRA 参数无梯度；优化器仅接收 LoRA 参数） |
| Adapter OFF == 基座 | 最大 logits 差 0.0；`adapter_off_equals_base=true` |
| OFF vs #21b general_base 归档块 | 最大绝对差 0.0（< 1e-4） |
| H1 教师 gate 复用 | 三 seed gate 通过：ΔCE −0.346687 CI [−0.349784, −0.343527]（3125 块） |
| 数据完整性 | 8 个数据 SHA 全匹配 #21 provenance；baseline blocks SHA 匹配 |
| 旧结果只读 | #21b/#21c/#21d/E2 历史结果与阈值未修改 |

## 3. 主结果（P3，seeds 42/43/44）

### 3.1 Benefit（通过）

| 指标 | 值 |
|---|---|
| 配对 Δ = general_test `adapter_ON − domain_kd` | **−0.233988**，95% CI **[−0.245108, −0.222385]** |
| per-seed Δ | seed42 −0.228276；seed43 −0.235690；seed44 −0.237999（全 <0） |
| `gap_domain`（#21b 冻结） | 0.401319 |
| `gap_adapter` = general `adapter_ON − adapter_OFF` | **0.167331**，95% CI **[0.164591, 0.170009]** |
| Benefit = `1 − gap_adapter/gap_domain`（gap_reduction） | **0.583048（58.3%）** ≥ 50% |
| 判定 | **passed** |

### 3.2 Retention（未通过）

| 指标 | 值 |
|---|---|
| 配对 Δ = domain_test `adapter_ON − domain_base` | **+0.326603**，95% CI **[+0.321835, +0.331381]** |
| per-seed Δ | seed42 +0.333206；seed43 +0.327196；seed44 +0.319407（全 >0，方向相反） |
| `ΔH1_control`（#21b 冻结） | −0.068102 |
| Retention ratio | **−4.795760**（负值：adapter 比 domain_base 更差；阈值 ≤0.8×ΔH1_control） |
| 判定 | **failed** |

> 解释口径：domain `adapter_ON − adapter_OFF`（Domain effect）为 **−0.068718**
> CI [−0.070732, −0.066701]，即相对冻结 general base 恢复了约与 H1 同量级的领域增益
> （PPL 9.644 → 9.003）；但 #21b `domain_base` 是从头在领域数据训练的强基线（domain PPL 6.495，
> CE 1.870971），远强于冻结 general base + 低秩 adapter（domain PPL 9.003，CE 2.197574）。
> 因此按预注册的 Retention 定义（对照 `domain_base`）判定失败，不能用 Domain effect 替代。

### 3.3 Interference（H3，描述性，独立于 verdict）

| 指标 | 值 |
|---|---|
| general_test `CE_ON − CE_OFF` | **+0.167331**，95% CI **[+0.164591, +0.170009]** |
| per-seed | seed42 +0.156717；seed43 +0.163002；seed44 +0.182275 |
| 分类 | **positive_interference**（通用 CE 显著变差） |
| general PPL | OFF 7.309 → ON 8.640 |
| domain_test `CE_ON − CE_OFF`（Domain effect） | −0.068718 CI [−0.070732, −0.066701] |
| domain PPL | OFF 9.644 → ON 9.003 |

结论：参数冻结保证 `base_weight_drift=0`，但**不等于行为保持**：adapter ON 在 general test 上
仍有显著正向干扰（+0.1673 CE），且 Loss 中的领域适应以通用回归为代价；H3 仅作描述性报告，
不改变 H2 判定。

### 3.4 PPL / CE 汇总

| 评测集 | arm | PPL | mean CE |
|---|---|---|---|
| domain_test | adapter_OFF（=general_base） | 9.644 | 2.266291 |
| domain_test | adapter_ON | 9.003 | 2.197574 |
| domain_test | domain_base（#21b） | 6.495 | 1.870971 |
| domain_test | domain_kd（#21b） | 6.067 | 1.802868 |
| general_test | adapter_OFF（=general_base） | 7.309 | 1.989071 |
| general_test | adapter_ON | 8.640 | 2.156402 |
| general_test | domain_kd（#21b） | 10.918 | 2.390390 |
| general_test | domain_base（#21b） | 11.074 | —（见 JSON `ppl`） |

（完整数值以 `step29/results/domain_adapt22.json` 为准。）

## 4. P1 / P2 诊断（不参与主 verdict）

| stage / 配置 | trainable / total | Benefit（gap 缩小） | gap_adapter | Retention Δ vs base | Retention ratio | general interference | domain effect |
|---|---|---|---|---|---|---|---|
| P1 主配置 seed42（诊断） | 5,120 / 513,664 | 59.29% | 0.156716 | +0.333206 | −4.855638 | +0.156716（positive） | −0.074438 |
| P2 r=2, α=4 seed42 | 2,560 / 511,104 | 63.82% | 0.139302 | +0.357112 | −5.204009 | +0.139302（positive） | −0.050532 |
| P2 r=8, α=16 seed42 | 10,240 / 518,784 | 54.74% | 0.174260 | +0.309078 | −4.504038 | +0.174260（positive） | −0.098566 |
| P3 主配置 3 seeds（正式） | 5,120 / 513,664 | 58.30% | 0.167331 | +0.326603 | −4.795760 | +0.167331（positive） | −0.068718 |

- P1/P2 仅输出 `diagnostic_only`（`final_verdict_applicable=false`）；不改变主配置、不参与最终 verdict；
- 容量诊断中 r=2 的 Benefit 最高但 Retention 更差；r=8 的 Retention 略好（仍是正 Δ，方向错误）
  且 domain effect 更强，但仍远未达到 Retention 阈值；三档均出现 general positive interference；
- P2 仅 seed42 单 seed 诊断；未做额外超参搜索或追加 seeds。

## 5. 最终判定（按 metrics §6）

| 条款 | 判定 |
|---|---|
| 数据/基座/教师 SHA / OFF==基座 | 全部通过（非 `integrity_failed`） |
| 基座冻结 / 非 LoRA 梯度 / 冻结失败 | 全部通过（非 `manipulation_failed`） |
| Benefit | **passed**（58.3% ≥ 50%；CI 上界 <0；3 seeds 全 <0） |
| Retention | **failed**（Δ +0.3266 > 0.8×(−0.0681)；3 seeds 全方向错误） |
| general `adapter_ON − domain_kd` CI 下界 >0（refuted） | 否（Δ −0.233988，CI 全 <0） |
| 顶层 verdict | **`partial`**（Benefit 通过但 Retention 未通过） |

**结论：** 参数隔离（冻结基座 + 低秩 LoRA）在冻结判据下**没有突破 #21 的通用回归/领域增益权衡**：
它取得 58.3% 的通用回归缓解（接近 #21b 20% replay 的 62.8%），但 Retention 判定失败，
且 general 行为干扰仍显著。跨机制对比（#21b replay 20% / #21c replay 10% / #21d late replay /
#22 LoRA）显示没有机制同时满足 Benefit ≥50% 与 Retention ≥80%；本轮不追加 seeds、不调参、
不修改阈值。若继续，需新预注册改变机制（如让冻结基座本身具备领域能力、或改变 Retention 参照），
不能把本结果包装成 confirmed。

## 6. 完整可验证数据包

归档于 `step29/results/`（checkpoints 保留在 Kaggle 输出、不提交 git，SHA 记录在 manifest/provenance）：

| 文件 | 作用 |
|---|---|
| `domain_adapt22.json` | 主结果（verdict `partial`、Benefit/Retention/Interference/PPL/dev_curves、P1/P2/P4 引用） |
| `domain_adapt22_blocks.npz` | 主结果原始 per-block CE：adapter_off/on × 3 seeds × domain/general test（3121/3136 块） |
| `domain_adapt22_provenance.json` | 数据/base/teacher SHA、代码指纹、命令、产物 SHA、P1/P2 产物 SHA |
| `domain_adapt22_manifest.json` | 平台/GPU/PyTorch/CUDA、checkpoint SHA（主/P1/P2）、产物 SHA |
| `domain_adapt22_p1.json` + `domain_adapt22_p1_blocks.npz` | P1 seed42 诊断 |
| `domain_adapt22_p2_summary.json` + `domain_adapt22_p2_r2a4*.{json,npz}` + `domain_adapt22_p2_r8a16*.{json,npz}` | P2 容量诊断汇总与两档结果 |
| `domain_adapt22_p4_verification.json` | P4 重算校验（`ok=true`，`errors=[]`） |

关键 SHA：
- main blocks `cdcdfab2acc51a7e77eca6cca25e309bb82668334441335ef572883a2229b789`
- result JSON `2db25a231f1cf9422a634d809052e73180db1d3a1a0328dba2124c85cfc63cc9`
- provenance `2ce0bdabca04fa5fb592ed33cb0796ef562b3a2981a923bf1897923ae84f0fbe`
- P4 verification `a19a46c1df1a63b370305d9117fa9899ee7c8edae88b32aae1153d689bfeb829`
- checkpoints（Kaggle 输出）：`seed42.pt 2d9e104a…`、`seed43.pt a65252a8…`、`seed44.pt 27f5c0a3…`（各 24,877 B）

验证命令（本地 CPU）：

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
.env/bin/python step29/verify_domain_adaptation22.py --check-fingerprints
# ok=true, errors=[]
```

## 7. 局限与未做的事

1. **P0 局限已由后续实验解决**（2026-12-25，`p0-intermediate-checkpoint-results.md`）：重训三档 `replay_kd` 保存 200–1000 checkpoint 后验证 **verdict=`not_confirmed`**——最终 step1000 在 domain/general 两轴均为最优，不存在更优中间 checkpoint；历史 #21b/c/d/#22 阈值与结论未修改；
2. **Retention 口径限制**：本轮 Retention 对照的是从零领域训练的 `domain_base`；
   参数隔离 adapter 相对于冻结 general base 的领域增益（−0.0687 CE）几乎等于 H1，
   但远低于 domain_base；若要改变对照口径必须新预注册，不能事后重算；
3. **规模/配置限制**：主配置单档（r4/α8, dropout0.1, 1000 steps），P2 仅 seed42 两档容量诊断，
   未做多教师、未做全参微调、未做其他 LoRA target/loss；结论仅适用于本冻结协议；
4. **H3 仅描述性**：positive interference 表明参数隔离不等于行为保持，但未改变 H2/verdict；
5. **GPU 结果仅一次正式运行**（version 2）；version 1 为 device bug 失败，
   未计入实验结果；未追加 seeds 或调参。
