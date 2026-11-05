"""GRPO (Group Relative Policy Optimization) training for RLHF.

GRPO (DeepSeek-R1 style) eliminates the value network by computing
advantages within each prompt's response group:

  For each prompt, sample G responses → compute rewards →
  advantage_i = (r_i - mean(r)) / (std(r) + eps)

Loss = -min(ratio * adv, clip(ratio) * adv) + kl_coef * KL(pi || pi_ref)

CLI:
    python grpo_train.py --steps 40 --batch-prompts 4 --group-size 4 \
                         --max-new-tokens 24 --lr 1e-4 --clip 0.2 \
                         --kl-coef 0.1 --reward rule --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).parent))
from _step11 import DecoderOnlyLM, DecoderOnlyLMConfig, SimpleTokenizer  # noqa: E402
from ppo_train import load_policy_checkpoint  # noqa: E402
from rewards import RuleReward, LengthHackReward, RMReward, compute_rewards  # noqa: E402
from rollout import sample_responses, sequence_logprobs  # noqa: E402


# ── 路径常量 ──────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent.resolve()
PREF_DATA      = PROJECT_ROOT.parent / "step13" / "data" / "preferences.jsonl"
RESULTS_DIR    = PROJECT_ROOT / "results"


# ================================================================
# 1. 训练配置
# ================================================================
@dataclass
class GRPOConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    vocab_size: int = 5025
    max_seq_len: int = 128
    steps: int = 40
    batch_prompts: int = 4
    group_size: int = 4
    max_new_tokens: int = 24
    lr: float = 1e-4
    clip_eps: float = 0.2
    k_epochs: int = 2
    kl_coef: float = 0.1
    reward: str = "rule"
    device: str = "cpu"
    seed: int = 42
    sft_checkpoint: str | None = None
    out_dir: str = "."
    checkpoint_dir: str = "checkpoints"


# ================================================================
# 2. GRPO Trainer
# ================================================================
class GRPOTrainer:
    def __init__(self, cfg: GRPOConfig, tokenizer: SimpleTokenizer, prompts: list[str]) -> None:
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.device = torch.device(cfg.device)
        self.pad_id = tokenizer.vocab.get("<pad>", 0)

        out_dir = Path(cfg.out_dir)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
        self.results_dir = out_dir / "results"
        cd = Path(cfg.checkpoint_dir)
        if not cd.is_absolute():
            cd = out_dir / cd
        self.checkpoints_dir = cd

        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        # ── 加载 vocab_size ──────────────────────────────────────
        actual_vocab = tokenizer.vocab_size_actual()
        final_vocab = max(cfg.vocab_size, ((actual_vocab + 7) // 8) * 8)

        # ── Policy Model ─────────────────────────────────────────
        mcfg = DecoderOnlyLMConfig(
            d_model=cfg.d_model, n_heads=cfg.n_heads, n_layers=cfg.n_layers,
            vocab_size=final_vocab, max_seq_len=cfg.max_seq_len,
        )
        if cfg.sft_checkpoint and Path(cfg.sft_checkpoint).exists():
            ckpt = torch.load(cfg.sft_checkpoint, map_location="cpu", weights_only=True)
            mcfg_dict = ckpt.get("model_config", {})
            full_cfg = ckpt.get("config", {})
            mcfg = DecoderOnlyLMConfig(
                d_model=mcfg_dict.get("d_model", cfg.d_model),
                n_heads=mcfg_dict.get("n_heads", cfg.n_heads),
                n_layers=mcfg_dict.get("n_layers", cfg.n_layers),
                vocab_size=mcfg_dict.get("vocab_size", final_vocab),
                max_seq_len=full_cfg.get("max_seq_len", cfg.max_seq_len),
                apply_lora=mcfg_dict.get("apply_lora", False),
                lora_rank=mcfg_dict.get("lora_rank", 4),
                lora_alpha=mcfg_dict.get("lora_alpha", 8.0),
            )
            self.policy = DecoderOnlyLM(mcfg).to(self.device)
            self.policy.load_state_dict(ckpt["model_state_dict"])
            print(f"[GRPO] 从 SFT checkpoint 加载 policy: {cfg.sft_checkpoint}")
        else:
            self.policy = DecoderOnlyLM(mcfg).to(self.device)
            print("[GRPO] 从头初始化 policy model")

        # ── Reference Model（冻结）───────────────────────────────
        ref_mcfg = DecoderOnlyLMConfig(
            d_model=mcfg.d_model, n_heads=mcfg.n_heads, n_layers=mcfg.n_layers,
            vocab_size=mcfg.vocab_size, max_seq_len=mcfg.max_seq_len,
            apply_lora=mcfg.apply_lora, lora_rank=mcfg.lora_rank,
            lora_alpha=mcfg.lora_alpha,
        )
        self.ref_policy = DecoderOnlyLM(ref_mcfg).to(self.device)
        self.ref_policy.load_state_dict(self.policy.state_dict())
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.ref_policy.eval()

        total_params = sum(p.numel() for p in self.policy.parameters())
        print(f"  Policy 参数量: {total_params:,}（无 value net）")

        # ── 奖励函数 ─────────────────────────────────────────────
        if cfg.reward == "length":
            self.reward_fn = LengthHackReward()
            print("[GRPO] 使用 LengthHackReward（reward hacking 演示）")
        else:
            self.reward_fn = RuleReward()
            print("[GRPO] 使用 RuleReward")

        # ── 优化器 ───────────────────────────────────────────────
        self.optimizer = AdamW(
            self.policy.parameters(),
            lr=cfg.lr,
            weight_decay=1e-2,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.steps, eta_min=cfg.lr * 0.1
        )

        self.log_data: list[dict[str, Any]] = []

    def _build_group_sequences(
        self,
        prompt_text: str,
        group_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """对一个 prompt 采样 group_size 条回复，拼接成完整序列并 padding。

        Returns:
            (input_ids, prompt_lens, response_texts)
              - input_ids:    (group_size, T)
              - prompt_lens:  (group_size,) 每个元素的 prompt token 数
              - response_texts: list[str]
        """
        p_ids = self.tokenizer.encode(prompt_text)
        prompt_len = len(p_ids)

        # 采样 group_size 条回复
        response_ids_list, response_texts = sample_responses(
            self.policy,
            self.tokenizer,
            [prompt_text] * group_size,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=1.0,
            top_k=20,
            device=str(self.device),
        )

        # 拼接 prompt + response，padding 到相同长度
        padded: list[list[int]] = []
        for r_ids in response_ids_list:
            full = p_ids + r_ids
            if len(full) > self.cfg.max_seq_len:
                full = full[:self.cfg.max_seq_len]
            if len(full) < self.cfg.max_seq_len:
                full = full + [self.pad_id] * (self.cfg.max_seq_len - len(full))
            padded.append(full[:self.cfg.max_seq_len])

        input_ids = torch.tensor(padded, dtype=torch.long, device=self.device)
        prompt_lens = torch.full((group_size,), prompt_len, dtype=torch.long, device=self.device)
        return input_ids, prompt_lens, response_texts

    def train_step(self) -> dict[str, float]:
        """执行一步 GRPO 训练。"""
        n = len(self.prompts)
        indices = torch.randperm(n, generator=torch.Generator().manual_seed(self.cfg.seed))[:self.cfg.batch_prompts]

        # 累积所有组的序列
        all_input_ids_list: list[torch.Tensor] = []
        all_prompt_lens_list: list[torch.Tensor] = []
        all_response_texts: list[list[str]] = []
        all_prompt_texts: list[str] = []

        for idx in indices.tolist():
            prompt_text = self.prompts[idx]
            input_ids, prompt_lens, resp_texts = self._build_group_sequences(
                prompt_text, self.cfg.group_size
            )
            all_input_ids_list.append(input_ids)
            all_prompt_lens_list.append(prompt_lens)
            all_response_texts.append(resp_texts)
            all_prompt_texts.append(prompt_text)

        # 合并为一个 batch
        G = self.cfg.group_size
        BP = self.cfg.batch_prompts
        total = BP * G

        input_ids = torch.cat(all_input_ids_list, dim=0)  # (BP*G, T)
        prompt_lens = torch.cat(all_prompt_lens_list, dim=0)  # (BP*G,)

        # 计算奖励（按组）
        all_rewards_flat: list[float] = []
        for resp_texts, prompt_text in zip(all_response_texts, all_prompt_texts):
            # 获取对应的 chosen 参考文本
            chosen = ""
            for line in open(PREF_DATA, "r", encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec["prompt"] == prompt_text:
                        chosen = rec.get("chosen", "")
                        break
                except (json.JSONDecodeError, KeyError):
                    continue
            group_rews = compute_rewards(self.reward_fn, [prompt_text] * G, resp_texts, [chosen] * G)
            all_rewards_flat.extend(group_rews)

        rewards = torch.tensor(all_rewards_flat, dtype=torch.float32, device=self.device)  # (BP*G,)

        # 计算组内 advantage
        # 按组 reshape: (BP, G)
        rewards_grp = rewards.view(BP, G)
        group_mean = rewards_grp.mean(dim=1, keepdim=True)  # (BP, 1)
        group_std = rewards_grp.std(dim=1, keepdim=True).clamp(min=1e-8)  # (BP, 1)
        advantages = (rewards_grp - group_mean) / group_std  # (BP, G)
        advantages_flat = advantages.reshape(-1)  # (BP*G,)

        # Log-probs (policy + ref)
        with torch.no_grad():
            pi_logprobs, _ = sequence_logprobs(self.policy, input_ids, prompt_lens, self.pad_id)
            ref_logprobs, _ = sequence_logprobs(self.ref_policy, input_ids, prompt_lens, self.pad_id)

        # PPO clipped surrogate（无 value loss，无 GAE）
        # 新旧 log-prob 统一在 eval 下计算，避免 dropout 噪声污染 ratio
        self.policy.eval()
        self.ref_policy.eval()

        policy_loss = torch.tensor(0.0, device=self.device)
        kl_ref = torch.tensor(0.0, device=self.device)
        approx_kl = 0.0
        clip_frac = 0.0

        for _ in range(self.cfg.k_epochs):
            new_logprobs, _ = sequence_logprobs(
                self.policy, input_ids, prompt_lens, self.pad_id
            )
            ratios = torch.exp(new_logprobs - pi_logprobs.detach())

            # KL 约束策略 vs reference
            kl_ref = (new_logprobs - ref_logprobs).mean()

            adv_clamped = advantages_flat.detach()
            surr1 = ratios * adv_clamped
            surr2 = torch.clamp(
                ratios, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps
            ) * adv_clamped
            policy_loss = -torch.min(surr1, surr2).mean()

            loss = policy_loss + self.cfg.kl_coef * kl_ref

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            approx_kl = (pi_logprobs - new_logprobs).mean().item()
            clip_frac = (
                torch.abs(ratios - 1.0) > self.cfg.clip_eps
            ).float().mean().item()

        # 指标
        clip_frac = (torch.abs(ratios - 1.0) > self.cfg.clip_eps).float().mean().item()
        entropy = self._compute_entropy(input_ids, prompt_lens)

        metrics = {
            "step": len(self.log_data),
            "mean_reward": float(rewards.mean().item()),
            "policy_loss": float(policy_loss.item()),
            "approx_kl": float(approx_kl),
            "kl_ref": float(kl_ref.item()),
            "clip_frac": clip_frac,
            "entropy": float(entropy.item()),
        }
        self.log_data.append(metrics)
        return metrics

    def _compute_entropy(self, input_ids: torch.Tensor, prompt_lens: torch.Tensor) -> torch.Tensor:
        """计算 completion 区间的 token 分布熵（平均）。"""
        with torch.no_grad():
            result = self.policy(input_ids)
            logits = result["logits"]
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
        B, T = input_ids.shape
        arange = torch.arange(T, device=input_ids.device).unsqueeze(0)
        comp_mask = (arange >= (prompt_lens.unsqueeze(1) - 1)).float()
        pad_mask = (input_ids != self.pad_id).float()
        effective = comp_mask * pad_mask
        num_eff = effective.sum(dim=1).clamp(min=1)
        entropy_per_token = -(probs * log_probs).sum(dim=-1)
        total_entropy = (entropy_per_token * effective).sum(dim=1) / num_eff
        return total_entropy.mean()

    def train(self) -> dict[str, Any]:
        """执行完整 GRPO 训练循环。"""
        print(f"[GRPO 训练] steps={self.cfg.steps}, batch={self.cfg.batch_prompts}, "
              f"group_size={self.cfg.group_size}, reward={self.cfg.reward}, "
              f"device={self.cfg.device}")
        start_time = time.time()
        self.best_mean_reward: float = float("-inf")
        self.best_step: int = 0
        self.best_metrics: dict[str, float] = {}

        for step in range(self.cfg.steps):
            metrics = self.train_step()
            if step % 10 == 0 or step == self.cfg.steps - 1:
                elapsed = time.time() - start_time
                print(
                    f"  Step {step:3d}/{self.cfg.steps} | "
                    f"reward={metrics['mean_reward']:.4f} | "
                    f"policy_loss={metrics['policy_loss']:.4f} | "
                    f"kl={metrics['approx_kl']:.4f} | "
                    f"clip={metrics['clip_frac']:.3f} | "
                    f"entropy={metrics['entropy']:.4f} | "
                    f"time={elapsed:.1f}s"
                )
            if metrics["mean_reward"] > self.best_mean_reward:
                self.best_mean_reward = metrics["mean_reward"]
                self.best_step = step
                self.best_metrics = dict(metrics)

        elapsed = time.time() - start_time
        print(f"\n[GRPO 训练完成] {self.cfg.steps} steps, 耗时 {elapsed:.1f}s")
        self._save_checkpoints(self.cfg.steps - 1, self.log_data[-1] if self.log_data else {})
        return {
            "log_data": self.log_data,
            "total_steps": self.cfg.steps,
            "elapsed_seconds": elapsed,
        }

    def save_results(self) -> Path:
        """保存训练结果 JSON。"""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / "grpo.json"
        serializable = {
            "log_data": self.log_data,
            "total_steps": self.cfg.steps,
            "config": asdict(self.cfg),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        print(f"[保存] 结果已保存到: {path}")
        return path

    def _save_checkpoints(self, final_step: int, final_metrics: dict[str, float]) -> None:
        """保存 latest 和 best policy checkpoints。"""
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        mcfg = self.policy.config
        model_config = {
            "d_model": mcfg.d_model,
            "n_heads": mcfg.n_heads,
            "n_layers": mcfg.n_layers,
            "vocab_size": mcfg.vocab_size,
            "max_seq_len": mcfg.max_seq_len,
            "apply_lora": getattr(mcfg, "apply_lora", False),
            "lora_rank": getattr(mcfg, "lora_rank", 0),
            "lora_alpha": getattr(mcfg, "lora_alpha", 0.0),
        }
        ckpt = {
            "model_state_dict": self.policy.state_dict(),
            "config": asdict(self.cfg),
            "model_config": model_config,
            "step": final_step,
            "final_metrics": {
                "mean_reward": final_metrics.get("mean_reward", 0.0),
                "approx_kl": final_metrics.get("approx_kl", 0.0),
                "entropy": final_metrics.get("entropy", 0.0),
                "clip_frac": final_metrics.get("clip_frac", 0.0),
            },
            "sft_checkpoint": self.cfg.sft_checkpoint,
            "tokenizer": "step11-char",
        }
        latest_path = self.checkpoints_dir / "grpo.pt"
        torch.save(ckpt, latest_path)
        print(f"[保存] GRPO latest checkpoint: {latest_path}")
        if self.best_metrics:
            best_ckpt = dict(ckpt)
            best_ckpt["step"] = self.best_step
            best_ckpt["final_metrics"] = {
                "mean_reward": self.best_metrics.get("mean_reward", 0.0),
                "approx_kl": self.best_metrics.get("approx_kl", 0.0),
                "entropy": self.best_metrics.get("entropy", 0.0),
                "clip_frac": self.best_metrics.get("clip_frac", 0.0),
            }
            best_path = self.checkpoints_dir / "grpo_best.pt"
            torch.save(best_ckpt, best_path)
            print(f"[保存] GRPO best checkpoint ({self.best_step} steps, reward={self.best_mean_reward:.4f}): {best_path}")


# ================================================================
# 3. 主函数
# ================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 14: GRPO 训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--k-epochs", type=int, default=2)
    parser.add_argument("--kl-coef", type=float, default=0.1)
    parser.add_argument("--reward", type=str, default="rule", choices=["rule", "length", "rm"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--sft-checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Policy checkpoint output directory (relative to --out)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GRPOConfig(
        steps=args.steps,
        batch_prompts=args.batch_prompts,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        clip_eps=args.clip,
        kl_coef=args.kl_coef,
        reward=args.reward,
        device=args.device,
        seed=args.seed,
        sft_checkpoint=(
            args.sft_checkpoint
            or (
                str(Path(__file__).parent.parent / "step11" / "checkpoints" / "latest.pt")
                if (Path(__file__).parent.parent / "step11" / "checkpoints" / "latest.pt").exists()
                else None
            )
        ),
        out_dir=args.out,
        checkpoint_dir=args.checkpoint_dir,
    )

    # 加载 tokenizer 和 prompts
    tokenizer = SimpleTokenizer()
    all_prompts: list[str] = []
    with open(PREF_DATA, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                all_prompts.append(rec["prompt"])
            except (json.JSONDecodeError, KeyError):
                continue

    # 也读取 chosen 用于 tokenizer 训练
    all_texts = all_prompts[:]
    with open(PREF_DATA, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                all_texts.append(rec.get("chosen", ""))
                all_texts.append(rec.get("rejected", ""))
            except (json.JSONDecodeError, KeyError):
                continue

    tokenizer.train_char_level(all_texts)
    print(f"[GRPO] Tokenizer vocab_size={tokenizer.vocab_size_actual()}, prompts={len(all_prompts)}")

    trainer = GRPOTrainer(cfg, tokenizer, all_prompts)
    results = trainer.train()
    trainer.save_results()

    if trainer.log_data:
        last = trainer.log_data[-1]
        first = trainer.log_data[0]
        print(f"\n=== GRPO 最终统计 ===")
        print(f"  初始 mean_reward: {first['mean_reward']:.4f}")
        print(f"  最终 mean_reward: {last['mean_reward']:.4f}")
        print(f"  最终 approx_kl:   {last['approx_kl']:.4f}")
        print(f"  最终 entropy:     {last['entropy']:.4f}")
        print(f"  总耗时:           {results['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
