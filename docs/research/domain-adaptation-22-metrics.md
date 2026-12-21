# #22 指标定义（协议澄清稿）：Benefit / Retention / Interference

> 状态：**FROZEN（2026-12-21 冻结）——未实现、未跑 GPU（冻结后进入实现与测试审查）。**  
> 口径与 #21b/#21c/#21d 完全一致：129-token 窗口、stride 128、全量块、块级配对 bootstrap
> 2000 次（seed=42，2.5%/97.5% 分位）；PPL = `exp(mean(CE))`（仅报告）。

## 1. 记号与输入块

对每个 seed `s ∈ {42,43,44}` 与每个评测集 `split ∈ {domain_test, general_test}`：

- `CE_OFF(s, b, split)`：Base / Adapter OFF 在第 `b` 块的 CE；
- `CE_ON(s, b, split)`：Base / Adapter ON 在第 `b` 块的 CE；
- 基线来自 #21b 已归档原始块 `step29/results/domain_replay_blocks.npz`（只读）：
  - `CE_domain_base(s,b)` = `test/domain_base/seed{s}/domain_test`
  - `CE_domain_kd(s,b)` = `test/domain_kd/seed{s}/domain_test`
  - `CE_general_base(s,b)` = `test/general_base/seed{s}/general_test`
- 块数：#21b 归档为 domain_test 3,121 块、general_test 3,136 块；#22 必须使用相同 tokenizer/
  数据 SHA 与相同窗口算法，块数与基线一一对应。

`mean_ce(X, split)` 定义为该臂 3 个 seed 全部块 CE 的等权平均。

## 2. 原有参考量（来自 #21b，冻结不变）

- `gap_domain = mean_ce(domain_kd, general_test) − mean_ce(general_base, general_test)`
  = **0.401319**（#21b 结果）；
- `ΔH1_control = mean_ce(domain_kd, domain_test) − mean_ce(domain_base, domain_test)`
  = **−0.068102**（#21b 结果）。

## 3. Benefit（沿用 #21b 的计算方法，arm 替换为 adapter_ON）

1. `gap_adapter = mean_ce(adapter_ON, general_test) − mean_ce(adapter_OFF, general_test)`
   （Adapter OFF 即冻结基座；integrity check 必须与 #21b `general_base` 块一致）；
2. `Benefit = 1 − gap_adapter / gap_domain`（`gap_domain > 0` 才有定义）；
3. 配对检验：general test 逐块 `Δ = CE_ON − CE_domain_kd`，2000 次块级 bootstrap 得到均值/95% CI，
   并报告 3 个 seed 的各自均值；
4. **Benefit 通过**：`gap_domain > 0`、`gap_adapter ≤ 0.5 × gap_domain`（即 Benefit ≥50%）、
   `Δ` 的 95% CI 上界 <0，且 3 个 seed 的 `mean_b Δ_s(b)` 全 <0；
5. 同时报告 `gap_adapter` 的逐块均值/CI 与 `gap_reduction = Benefit`。

> 等价地：在冻结基座前提下 `gap_adapter` 就是 `Interference_general` 的均值；Benefit≥50%
> 意味着通用回归差距不超过 #21 domain_kd 回归差距的一半。

## 4. Retention（沿用 #21b 的计算方法，arm 替换为 adapter_ON）

1. `Δ_adapter_vs_base = mean_ce(adapter_ON, domain_test) − mean_ce(domain_base, domain_test)`；
2. `Retention = Δ_adapter_vs_base / ΔH1_control`（两者均为负；`ΔH1_control >= 0` 时不可判定）；
3. 配对检验：domain test 逐块 `Δ = CE_ON − CE_domain_base`，2000 次块级 bootstrap；
4. **Retention 通过**：`Δ_adapter_vs_base ≤ 0.8 × ΔH1_control`（保留 ≥80% H1 效应幅度）、
   `Δ` 的 95% CI 上界 <0，且 3 个 seed 的 `mean_b Δ_s(b)` 全 <0。

## 5. Interference（H3，区别于 Retention）

对同一冻结基座比较 Adapter ON 与 OFF：

- **Interference_general**：general test 逐块 `Δ_int(b) = CE_ON − CE_OFF`，2000 次块级 bootstrap
  得均值/95% CI 与 per-seed；报告 OFF/ON 的 general PPL；
  - `positive_interference`：CI 下界 >0（适配器启用后通用 CE 显著变差）；
  - `no_detectable_interference`：CI 包含 0；
  - `negative_interference`：CI 上界 <0（通用 CE 变好）；
- **Domain effect（领域增益）**：domain test 逐块 `Δ_dom(b) = CE_ON − CE_OFF`（负值表示领域变好），
  同样报告均值/CI/PPL；这是领域能力变化，不称为“干扰”；
- **Base weight drift**：训练前后基座所有非 LoRA 参数的 SHA256 差异（必须为 0）；Adapter OFF
  在 general test 上必须与 #21b `general_base` 归档块一致（逐块差值绝对值 <1e-6 或结果中的
  数值误差阈值，由实现审查固定并记录）；
- H3 的结论只作描述性报告：参数冻结排除“基座权重遗忘”，但若 `Interference_general` 显著 >0，
  则说明行为干扰存在，参数冻结不等于行为保持。

## 6. Verdict 规则（与预注册一致）

| 条件 | 顶层 verdict |
|---|---|
| 数据/基座/教师 SHA 不匹配，或 OFF 与基座不一致 | `integrity_failed` |
| 基座权重变化 / 非 LoRA 参数有梯度 / 冻结失败 | `manipulation_failed` |
| Benefit 通过且 Retention 通过 | `confirmed` |
| Benefit 通过但 Retention 未通过 | `partial` |
| general test 上 `adapter_ON − domain_kd` 的 95% CI 下界 >0（方向相反） | `refuted` |
| 其他（未同时满足两阈值且非 refuted） | `not_confirmed` |

H1 的操纵检查通过与否单独记录；H3 的 Interference 分类单独记录；不因 H3 改变 H2 判定。

## 7. 结果必须包含的字段（未来实现）

- `seeds`, `steps`, `batch_size`, `seq_len`, `lr`, `alpha`, `temperature`, LoRA config
  （rank/alpha/dropout/target_modules）、base checkpoint SHA256、teacher SHA256；
- `manipulation`: base weight drift=0、trainable param count/ratio、only-LoRA grad check、OFF==base check；
- `benefit`: delta/CI/per_seed/gap_domain/gap_adapter/gap_reduction/passed；
- `retention`: delta/CI/per_seed/delta_replay_vs_base/delta_h1_control/passed；
- `interference`: general/delta/CI/per_seed/classification、domain_effect、PPL ON/OFF；
- `ppl`: domain_test / general_test 的 base_off、adapter_on、reference 三臂；
- `dev_curves`（domain/general dev，每 200 步，Adapter ON）；
- `blocks` 原始数组清单与 SHA256、provenance/manifest/checkpoints SHA。
