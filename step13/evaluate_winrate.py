#!/usr/bin/env python3
"""
Step 13：评估 Win Rate（策略 vs 基线）
=======================================
从偏好数据中采样 held-out 提示，分别用 policy checkpoint 和 baseline
checkpoint 生成回复，通过规则评估器打分，统计 win/tie/loss。

若提供 RM checkpoint，额外报告 policy 与 baseline 的平均 RM reward。

用法：
    python evaluate_winrate.py \
        --policy-checkpoint checkpoints/dpo.pt \
        --baseline-checkpoint ../step11/checkpoints/latest.pt \
        --rm-checkpoint checkpoints/rm.pt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

try:
    from reward_model import RewardModel
    from _step11 import (
        DecoderOnlyLM,
        DecoderOnlyLMConfig,
        SimpleTokenizer,
        InstructionSample,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent / "step11"))
    from model import DecoderOnlyLM, DecoderOnlyLMConfig  # noqa: F401
    from reward_model import RewardModel  # noqa: F401
    from sft_lora import SimpleTokenizer, InstructionSample  # noqa: F401

try:
    from make_preference_data import PREF_DATA as _PF
    PREF_DATA = _PF
except ImportError:
    PREF_DATA = Path(__file__).parent / "data" / "preferences.jsonl"


# ── 规则评估器 ────────────────────────────────────────────────────
@dataclass
class ScoreResult:
    format_score: float    # 0.0 或 1.0
    keyword_overlap: float  # Jaccard-like overlap with reference
    length_score: float     # 长度合理性 (0~1)
    total: float


def rule_judge(
    generated: str,
    reference: str,
    instruction: str,
) -> ScoreResult:
    """
    规则评分：
      - format_score: 生成结果包含 "输出：" 结构或非空得 1.0
      - keyword_overlap: 词级 Jaccard 相似度
      - length_score: 生成长度与参考长度相近得高分（惩罚过短或过长）
    """
    # Format score
    has_structure = ("输出：" in generated) or (generated.strip() != "")
    format_score = 1.0 if has_structure else 0.0

    # Keyword overlap (Jaccard)
    def tokenize_words(text: str) -> set[str]:
        # 简单分词：按字符和常见分隔符
        import re
        words = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+|\d+", text.lower())
        return set(words)

    ref_words  = tokenize_words(reference)
    gen_words  = tokenize_words(generated)
    if not ref_words and not gen_words:
        keyword_overlap = 1.0
    elif not ref_words or not gen_words:
        keyword_overlap = 0.0
    else:
        intersection = len(ref_words & gen_words)
        union = len(ref_words | gen_words)
        keyword_overlap = intersection / union if union > 0 else 0.0

    # Length score
    ref_len = len(reference.strip())
    gen_len = len(generated.strip())
    if ref_len == 0:
        length_score = 1.0 if gen_len < 50 else 0.5
    else:
        ratio = gen_len / ref_len
        if 0.5 <= ratio <= 2.0:
            length_score = 1.0
        elif 0.25 <= ratio <= 3.0:
            length_score = 0.5
        else:
            length_score = 0.0

    total = format_score * 0.3 + keyword_overlap * 0.4 + length_score * 0.3
    return ScoreResult(format_score, keyword_overlap, length_score, total)


# ── 生成函数 ──────────────────────────────────────────────────────
def generate_with_model(
    model: DecoderOnlyLM,
    tokenizer: SimpleTokenizer,
    prompt_text: str,
    max_new_tokens: int = 30,
    temperature: float = 0.7,
    device: str = "cpu",
) -> str:
    model.eval()
    token_ids = tokenizer.encode(prompt_text)
    input_tensor = torch.tensor([token_ids], dtype=torch.long).to(device)
    with torch.no_grad():
        generated = model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=20,
        )
    generated_ids = generated[0].tolist()
    return tokenizer.decode(generated_ids)


# ── 主评估 ────────────────────────────────────────────────────────
def run_evaluation(
    policy_checkpoint: Optional[Path],
    baseline_checkpoint: Optional[Path],
    rm_checkpoint: Optional[Path],
    data_path: Path,
    num_samples: int = 20,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    rng = random.Random(seed)

    # 加载 tokenizer
    tokenizer = SimpleTokenizer()
    all_texts: list[str] = []
    samples: list[dict] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                samples.append(rec)
                all_texts.append(rec.get("prompt", ""))
                all_texts.append(rec.get("chosen", ""))
                all_texts.append(rec.get("rejected", ""))
            except json.JSONDecodeError:
                continue
    tokenizer.train_char_level(all_texts)

    # 采样 held-out 子集
    held_out = rng.sample(samples, min(num_samples, len(samples)))

    # 加载 Policy Model
    policy_model: Optional[DecoderOnlyLM] = None
    if policy_checkpoint and policy_checkpoint.exists():
        ckpt = torch.load(policy_checkpoint, map_location=device, weights_only=True)
        # DPO checkpoint stores config at top level; SFT-style under model_config
        mcfg_dict = ckpt.get("config", ckpt.get("model_config", {}))
        full_cfg = ckpt.get("config", {})
        # 从 state_dict 推断 apply_lora
        sd_keys = ckpt.get("model_state_dict", {})
        has_lora = any("lora" in k for k in sd_keys)
        cfg = DecoderOnlyLMConfig(
            d_model=mcfg_dict.get("d_model", 256),
            n_heads=mcfg_dict.get("n_heads", 8),
            n_layers=mcfg_dict.get("n_layers", 4),
            vocab_size=mcfg_dict.get("vocab_size", tokenizer.vocab_size_actual()),
            max_seq_len=full_cfg.get("max_seq_len", 256),
            apply_lora=mcfg_dict.get("apply_lora", has_lora),
            lora_rank=mcfg_dict.get("lora_rank", 4),
            lora_alpha=mcfg_dict.get("lora_alpha", 8.0),
        )
        policy_model = DecoderOnlyLM(cfg).to(device)
        policy_model.load_state_dict(ckpt["model_state_dict"])
        policy_model.eval()
        print(f"[Eval] Policy model loaded from {policy_checkpoint}")
    else:
        print("[Warn] 未提供 policy checkpoint，跳过策略生成")

    # 加载 Baseline Model（SFT checkpoint）
    baseline_model: Optional[DecoderOnlyLM] = None
    if baseline_checkpoint and baseline_checkpoint.exists():
        ckpt = torch.load(baseline_checkpoint, map_location=device, weights_only=True)
        mcfg_dict = ckpt.get("model_config", ckpt.get("config", {}))
        full_cfg = ckpt.get("config", {})
        sd_keys = ckpt.get("model_state_dict", {})
        has_lora = any("lora" in k for k in sd_keys)
        cfg = DecoderOnlyLMConfig(
            d_model=mcfg_dict.get("d_model", 256),
            n_heads=mcfg_dict.get("n_heads", 8),
            n_layers=mcfg_dict.get("n_layers", 4),
            vocab_size=mcfg_dict.get("vocab_size", tokenizer.vocab_size_actual()),
            max_seq_len=full_cfg.get("max_seq_len", 256),
            apply_lora=mcfg_dict.get("apply_lora", has_lora),
            lora_rank=mcfg_dict.get("lora_rank", 4),
            lora_alpha=mcfg_dict.get("lora_alpha", 8.0),
        )
        baseline_model = DecoderOnlyLM(cfg).to(device)
        baseline_model.load_state_dict(ckpt["model_state_dict"])
        baseline_model.eval()
        print(f"[Eval] Baseline model loaded from {baseline_checkpoint}")
    else:
        print("[Warn] 未提供 baseline checkpoint，跳过基线生成")

    # 加载 Reward Model
    rm_model: Optional[RewardModel] = None
    if rm_checkpoint and rm_checkpoint.exists():
        rm_model = RewardModel.load(rm_checkpoint, device=device)
        rm_model.eval()
        print(f"[Eval] Reward model loaded from {rm_checkpoint}")

    # 评估
    results = {
        "num_samples": len(held_out),
        "policy_win": 0,
        "baseline_win": 0,
        "tie": 0,
        "policy_scores": [],
        "baseline_scores": [],
        "rm_policy_rewards": [],
        "rm_baseline_rewards": [],
        "details": [],
    }

    pad_id = tokenizer.vocab.get("<pad>", 0)

    for i, rec in enumerate(held_out):
        prompt_text = rec["prompt"]
        reference   = rec["chosen"]
        instruction = rec.get("instruction", "")

        # 生成
        policy_gen  = generate_with_model(policy_model,  tokenizer, prompt_text) if policy_model  else ""
        baseline_gen = generate_with_model(baseline_model, tokenizer, prompt_text) if baseline_model else ""

        # 规则评分
        policy_score  = rule_judge(policy_gen,  reference, instruction) if policy_gen else ScoreResult(0, 0, 0, 0)
        baseline_score = rule_judge(baseline_gen, reference, instruction) if baseline_gen else ScoreResult(0, 0, 0, 0)

        # 判定胜负
        if policy_score.total > baseline_score.total:
            results["policy_win"] += 1
        elif policy_score.total < baseline_score.total:
            results["baseline_win"] += 1
        else:
            results["tie"] += 1

        results["policy_scores"].append(policy_score.total)
        results["baseline_scores"].append(baseline_score.total)

        results["details"].append({
            "index": i,
            "instruction": instruction,
            "policy_gen": policy_gen,
            "baseline_gen": baseline_gen,
            "reference": reference,
            "policy_score": round(policy_score.total, 3),
            "baseline_score": round(baseline_score.total, 3),
        })

        # RM reward
        if rm_model:
            for label, gen_text, reward_list in [
                ("policy",  policy_gen,  results["rm_policy_rewards"]),
                ("baseline", baseline_gen, results["rm_baseline_rewards"]),
            ]:
                if gen_text:
                    full_text = f"{prompt_text}{gen_text}"
                    ids = tokenizer.encode(full_text)
                    tensor = torch.tensor([ids[:128]], dtype=torch.long).to(device)
                    mask = (tensor != pad_id).long()
                    with torch.no_grad():
                        reward = rm_model(tensor, mask).item()
                    reward_list.append(reward)

    # 汇总
    total = results["policy_win"] + results["baseline_win"] + results["tie"]
    results["policy_win_rate"] = results["policy_win"] / max(total, 1)
    results["baseline_win_rate"] = results["baseline_win"] / max(total, 1)
    results["policy_avg_score"] = sum(results["policy_scores"]) / max(len(results["policy_scores"]), 1)
    results["baseline_avg_score"] = sum(results["baseline_scores"]) / max(len(results["baseline_scores"]), 1)

    if results["rm_policy_rewards"]:
        results["rm_policy_avg_reward"] = sum(results["rm_policy_rewards"]) / len(results["rm_policy_rewards"])
    if results["rm_baseline_rewards"]:
        results["rm_baseline_avg_reward"] = sum(results["rm_baseline_rewards"]) / len(results["rm_baseline_rewards"])

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 13: Win Rate 评估",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--policy-checkpoint", type=str, default=None,
                        help="DPO 策略 checkpoint")
    parser.add_argument("--baseline-checkpoint", type=str, default=None,
                        help="SFT baseline checkpoint")
    parser.add_argument("--rm-checkpoint", type=str, default=None,
                        help="Reward Model checkpoint")
    parser.add_argument("--data", type=str, default=str(PREF_DATA))
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str, default=None,
                        help="输出 JSON 路径（默认同目录 results/winrate.json）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)

    results = run_evaluation(
        policy_checkpoint=Path(args.policy_checkpoint) if args.policy_checkpoint else None,
        baseline_checkpoint=Path(args.baseline_checkpoint) if args.baseline_checkpoint else None,
        rm_checkpoint=Path(args.rm_checkpoint) if args.rm_checkpoint else None,
        data_path=data_path,
        num_samples=args.num_samples,
        seed=args.seed,
        device=args.device,
    )

    out_path = Path(args.out) if args.out else Path(__file__).parent / "results" / "winrate.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        # 排除不可序列化的 details 中的长文本
        out_results = {k: v for k, v in results.items() if k != "details"}
        json.dump(out_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"评估结果（{results['num_samples']} 样本）：")
    print(f"  Policy Win:   {results['policy_win']} ({results['policy_win_rate']*100:.1f}%)")
    print(f"  Baseline Win: {results['baseline_win']} ({results['baseline_win_rate']*100:.1f}%)")
    print(f"  Tie:          {results['tie']}")
    print(f"  Policy Avg Score:  {results['policy_avg_score']:.3f}")
    print(f"  Baseline Avg Score:{results['baseline_avg_score']:.3f}")
    if "rm_policy_avg_reward" in results:
        print(f"  RM Policy Reward:  {results['rm_policy_avg_reward']:.4f}")
    if "rm_baseline_avg_reward" in results:
        print(f"  RM Baseline Reward:{results['rm_baseline_avg_reward']:.4f}")
    print(f"{'='*50}")
    print(f"[保存] 结果已保存到: {out_path}")


if __name__ == "__main__":
    main()
