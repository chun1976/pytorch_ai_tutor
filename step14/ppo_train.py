"""PPO (Proximal Policy Optimization) training for RLHF.

Architecture:
  - Policy:   DecoderOnlyLM (full params, optionally from SFT checkpoint)
  - Value:    Same backbone + scalar head (trained online)
  - Reference: Frozen copy of initial policy

Training loop per step:
  1. Sample a batch of prompts
  2. Roll out responses using current policy
  3. Compute rewards (rule / length / RM)
  4. Compute log-probs under policy and ref (for importance ratio + KL)
  5. Compute values and GAE advantages
  6. PPO clipped surrogate + value loss + KL penalty → backward + step

CLI:
    python ppo_train.py --steps 60 --batch-prompts 4 --max-new-tokens 24 \
                        --lr 1e-4 --clip 0.2 --kl-coef 0.1 --reward rule --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

# 按路径加载 step11 模块（避免与 step12/model.py 冲突）
sys.path.insert(0, str(Path(__file__).parent))
from _step11 import DecoderOnlyLM, DecoderOnlyLMConfig, SimpleTokenizer  # noqa: E402
from rewards import RuleReward, LengthHackReward, RMReward, compute_rewards  # noqa: E402
from rollout import sample_responses, sequence_logprobs, compute_gae  # noqa: E402


# ── 路径常量 ──────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent.resolve()
PREF_DATA      = PROJECT_ROOT.parent / "step13" / "data" / "preferences.jsonl"
RM_CKPT        = PROJECT_ROOT.parent / "step13" / "checkpoints" / "rm.pt"
SFT_CKPT       = PROJECT_ROOT.parent / "step11" / "checkpoints" / "latest.pt"
RESULTS_DIR    = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"


# ================================================================
# 1. Value Network
# ================================================================
class ValueHead(nn.Module):
    """在 DecoderOnlyLM backbone 上附加逐位置标量价值头。

    输出 (B, T)，每个位置一个 value，用于 GAE 计算。
    """

    def __init__(self, backbone: DecoderOnlyLM) -> None:
        super().__init__()
        self.backbone = backbone
        config = backbone.config
        self.head = nn.Linear(config.d_model, 1)

    def forward(self, input_ids: torch.Tensor, prompt_lens: torch.Tensor) -> torch.Tensor:
        """前向传播，返回每个位置的 value (B, T)。"""
        x = self.backbone.embed(input_ids)
        x = self.backbone.dropout(x)
        for block in self.backbone.blocks:
            x = block(x)
        x = self.backbone.norm(x)  # (B, T, d_model)
        return self.head(x).squeeze(-1)  # (B, T)


# ================================================================
# 2. 训练配置
# ================================================================
@dataclass
class PPOConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    vocab_size: int = 5025
    max_seq_len: int = 128
    steps: int = 60
    batch_prompts: int = 4
    max_new_tokens: int = 24
    lr: float = 1e-4
    clip_eps: float = 0.2
    k_epochs: int = 2               # 每个 rollout batch 的内部更新轮数
    kl_coef: float = 0.1
    gamma: float = 1.0
    gae_lambda: float = 0.95
    reward: str = "rule"           # "rule" | "length"
    device: str = "cpu"
    seed: int = 42
    sft_checkpoint: str | None = None
    out_dir: str = "."
    checkpoint_dir: str = "checkpoints"


# ================================================================
# 3. PPO Trainer
# ================================================================
class PPOTrainer:
    def __init__(self, cfg: PPOConfig, tokenizer: SimpleTokenizer, prompts: list[str]) -> None:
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

        # 预加载 chosen 映射
        self._preload_chosen_map()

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
            print(f"[PPO] 从 SFT checkpoint 加载 policy: {cfg.sft_checkpoint}")
        else:
            self.policy = DecoderOnlyLM(mcfg).to(self.device)
            print("[PPO] 从头初始化 policy model")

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

        # ── Value Network ────────────────────────────────────────
        # value backbone 独立初始化，不需要 LoRA 分支
        value_mcfg = DecoderOnlyLMConfig(
            d_model=mcfg.d_model, n_heads=mcfg.n_heads, n_layers=mcfg.n_layers,
            vocab_size=mcfg.vocab_size, max_seq_len=mcfg.max_seq_len,
            apply_lora=False,
        )
        self.value_net = ValueHead(DecoderOnlyLM(value_mcfg)).to(self.device)
        # 共享 backbone 初始权重（value 的 backbone 独立于 policy）
        # 注意：value_net.backbone 是独立副本，不与 policy 共享参数

        total_policy_params = sum(p.numel() for p in self.policy.parameters())
        total_value_params = sum(p.numel() for p in self.value_net.parameters())
        print(f"  Policy 参数量: {total_policy_params:,}")
        print(f"  Value  参数量: {total_value_params:,}")

        # ── 奖励函数 ─────────────────────────────────────────────
        if cfg.reward == "length":
            self.reward_fn = LengthHackReward()
            print("[PPO] 使用 LengthHackReward（reward hacking 演示）")
        elif cfg.reward == "rm":
            self.reward_fn = RMReward(RM_CKPT)
        else:
            self.reward_fn = RuleReward()
            print("[PPO] 使用 RuleReward")

        # ── 优化器 ───────────────────────────────────────────────
        self.optimizer = AdamW(
            list(self.policy.parameters()) + list(self.value_net.parameters()),
            lr=cfg.lr,
            weight_decay=1e-2,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.steps, eta_min=cfg.lr * 0.1
        )

        self.log_data: list[dict[str, Any]] = []

    def _preload_chosen_map(self) -> None:
        """从 preference 数据预加载 prompt→chosen 映射。"""
        self.chosen_map: dict[str, str] = {}
        with open(PREF_DATA, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self.chosen_map[rec["prompt"]] = rec.get("chosen", "")
                except (json.JSONDecodeError, KeyError):
                    continue

    def _build_sequences(
        self, prompt_texts: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
        """对一批 prompt 文本进行 roll-out，返回 (input_ids, prompt_lens, texts, decoded)。"""
        response_ids, response_texts = sample_responses(
            self.policy,
            self.tokenizer,
            prompt_texts,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=1.0,
            top_k=20,
            device=str(self.device),
        )
        # 拼接成完整序列 [prompt + response]
        full_ids_list: list[list[int]] = []
        prompt_lens_list: list[int] = []
        for i, text in enumerate(prompt_texts):
            p_ids = self.tokenizer.encode(text)
            r_ids = response_ids[i]
            full = p_ids + r_ids
            # 截断到 max_seq_len
            if len(full) > self.cfg.max_seq_len:
                full = full[:self.cfg.max_seq_len]
            full_ids_list.append(full)
            prompt_lens_list.append(len(p_ids))

        pad_id = self.pad_id
        max_len = max(len(s) for s in full_ids_list) if full_ids_list else self.cfg.max_seq_len
        padded: list[list[int]] = []
        real_lens: list[int] = []
        for s in full_ids_list:
            if len(s) < max_len:
                s = s + [pad_id] * (max_len - len(s))
            padded.append(s[:max_len])
            real_lens.append(len(s))

        input_ids = torch.tensor(padded, dtype=torch.long, device=self.device)
        prompt_lens = torch.tensor(prompt_lens_list, dtype=torch.long, device=self.device)
        return input_ids, prompt_lens, prompt_texts, response_texts

    def _get_rewards(
        self,
        prompt_texts: list[str],
        response_texts: list[str],
        chosen_texts: list[str],
    ) -> list[float]:
        """计算奖励分数。"""
        return compute_rewards(self.reward_fn, prompt_texts, response_texts, chosen_texts)

    def train_step(self) -> dict[str, float]:
        """执行一步 PPO 训练。

        Returns:
            日志字典
        """
        # 1. 采样 prompt 批次
        n = len(self.prompts)
        indices = torch.randperm(n, generator=torch.Generator().manual_seed(self.cfg.seed))[:self.cfg.batch_prompts]
        batch_prompts = [self.prompts[i] for i in indices.tolist()]
        # 对应的 chosen 文本（从 preference 数据获取）
        batch_chosen = [self.chosen_map.get(self.prompts[i], "") for i in indices.tolist()]

        # 2. Rollout
        input_ids, prompt_lens, _, response_texts = self._build_sequences(batch_prompts)
        B, T = input_ids.shape

        # 3. 奖励
        rewards_float = self._get_rewards(batch_prompts, response_texts, batch_chosen)
        rewards = torch.tensor(rewards_float, dtype=torch.float32, device=self.device)

        # 4. Log-probs (policy + ref)
        with torch.no_grad():
            pi_logprobs, _ = sequence_logprobs(self.policy, input_ids, prompt_lens, self.pad_id)
            ref_logprobs, _ = sequence_logprobs(self.ref_policy, input_ids, prompt_lens, self.pad_id)

        # 5. Values (B, T)
        values = self.value_net(input_ids, prompt_lens)  # (B, T)

        # 6. GAE advantages
        # rewards 分布在 completion 位置（从 prompt_len-1 开始，与 logprob mask 对齐）
        reward_dist = torch.zeros(B, T, device=self.device)
        for b in range(B):
            pl = max(prompt_lens[b].item() - 1, 0)
            for t in range(pl, T):
                reward_dist[b, t] = rewards[b] / max(T - pl, 1)
        mask = (torch.arange(T, device=self.device).unsqueeze(0)
                >= (prompt_lens.unsqueeze(1) - 1)).float()
        advantages, returns = compute_gae(values, reward_dist, mask,
                                          gamma=self.cfg.gamma, lambda_=self.cfg.gae_lambda)
        # advantages: (B, T) → 对 completion 位置求平均得到每样本的 advantage
        comp_mask_1d = mask
        num_comp = comp_mask_1d.sum(dim=1).clamp(min=1)
        advantages_flat = (advantages * comp_mask_1d).sum(dim=1) / num_comp  # (B,)
        returns_flat = (returns * comp_mask_1d).sum(dim=1) / num_comp        # (B,)
        # 标准化 advantage，稳定 PPO；必须 detach，否则 value 图会被复用
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (
            advantages_flat.std() + 1e-8
        )
        advantages_flat = advantages_flat.detach()

        # 7. PPO update：多个 inner epoch，ratio 才会真正偏离 1，clip 才有意义
        self.policy.eval()
        self.value_net.eval()
        self.ref_policy.eval()

        policy_loss = torch.tensor(0.0, device=self.device)
        value_loss = torch.tensor(0.0, device=self.device)
        kl_ref = torch.tensor(0.0, device=self.device)
        approx_kl = 0.0
        clip_frac = 0.0

        for _ in range(self.cfg.k_epochs):
            new_logprobs, _ = sequence_logprobs(
                self.policy, input_ids, prompt_lens, self.pad_id
            )
            # importance ratio：相对 rollout 时的行为策略
            ratios = torch.exp(new_logprobs - pi_logprobs.detach())

            # KL 惩罚应约束「策略 vs reference」，而不是 old vs new
            kl_ref = (new_logprobs - ref_logprobs).mean()

            # PPO clipped surrogate
            surr1 = ratios * advantages_flat
            surr2 = torch.clamp(
                ratios, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps
            ) * advantages_flat
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss：每轮重新前向，避免复用已释放的计算图
            values_pred = self.value_net(input_ids, prompt_lens)
            values_flat = (values_pred * comp_mask_1d).sum(dim=1) / num_comp
            value_loss = F.mse_loss(values_flat, returns_flat.detach())

            loss = policy_loss + 0.5 * value_loss + self.cfg.kl_coef * kl_ref

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.policy.parameters()) + list(self.value_net.parameters()), 1.0
            )
            self.optimizer.step()
            self.scheduler.step()

            approx_kl = (pi_logprobs - new_logprobs).mean().item()
            clip_frac = (
                torch.abs(ratios - 1.0) > self.cfg.clip_eps
            ).float().mean().item()

        # 8. 收集指标
        entropy = self._compute_entropy(input_ids, prompt_lens, B).item()

        metrics = {
            "step": len(self.log_data),
            "mean_reward": float(rewards.mean().item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "approx_kl": float(approx_kl),
            "kl_ref": float(kl_ref.item()),
            "clip_frac": clip_frac,
            "entropy": entropy,
        }
        self.log_data.append(metrics)
        return metrics

    def _compute_entropy(self, input_ids: torch.Tensor, prompt_lens: torch.Tensor, B: int) -> torch.Tensor:
        """计算 completion 区间的 token 分布熵（平均）。"""
        with torch.no_grad():
            result = self.policy(input_ids)
            logits = result["logits"]  # (B, T, V)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)

        # 仅统计 completion 位置（prompt_len 之后）
        T = input_ids.shape[1]
        arange = torch.arange(T, device=input_ids.device).unsqueeze(0)
        comp_mask = (arange > prompt_lens.unsqueeze(1)).float()  # (B, T)
        # 排除 padding
        pad_mask = (input_ids != self.pad_id).float()
        effective = comp_mask * pad_mask
        num_eff = effective.sum(dim=1).clamp(min=1)

        # 熵 = -sum(p * log(p))，逐位置计算
        entropy_per_token = -(probs * log_probs).sum(dim=-1)  # (B, T)
        total_entropy = (entropy_per_token * effective).sum(dim=1) / num_eff
        return total_entropy.mean()

    def train(self) -> dict[str, Any]:
        """执行完整 PPO 训练循环。"""
        print(f"[PPO 训练] steps={self.cfg.steps}, batch={self.cfg.batch_prompts}, "
              f"reward={self.cfg.reward}, device={self.cfg.device}")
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
        print(f"\n[PPO 训练完成] {self.cfg.steps} steps, 耗时 {elapsed:.1f}s")
        self._save_checkpoints(self.cfg.steps - 1, self.log_data[-1] if self.log_data else {})
        return {
            "log_data": self.log_data,
            "total_steps": self.cfg.steps,
            "elapsed_seconds": elapsed,
        }

    def save_results(self) -> Path:
        """保存训练结果 JSON。"""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / "ppo.json"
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
        latest_path = self.checkpoints_dir / "ppo.pt"
        torch.save(ckpt, latest_path)
        print(f"[保存] PPO latest checkpoint: {latest_path}")
        if self.best_metrics:
            best_ckpt = dict(ckpt)
            best_ckpt["step"] = self.best_step
            best_ckpt["final_metrics"] = {
                "mean_reward": self.best_metrics.get("mean_reward", 0.0),
                "approx_kl": self.best_metrics.get("approx_kl", 0.0),
                "entropy": self.best_metrics.get("entropy", 0.0),
                "clip_frac": self.best_metrics.get("clip_frac", 0.0),
            }
            best_path = self.checkpoints_dir / "ppo_best.pt"
            torch.save(best_ckpt, best_path)
            print(f"[保存] PPO best checkpoint  ({self.best_step} steps, reward={self.best_mean_reward:.4f}): {best_path}")


# ================================================================
# 4. Checkpoint Loader
# ================================================================
def load_policy_checkpoint(path: str | Path, device: str = "cpu") -> tuple[DecoderOnlyLM, dict]:
    """加载 PPO/GRPO policy checkpoint，返回 (model, checkpoint_dict)。

    Args:
        path:    checkpoint .pt 文件路径
        device:  加载设备，默认 cpu

    Returns:
        (policy_model, full_checkpoint_dict)
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mc = ckpt["model_config"]
    mcfg = DecoderOnlyLMConfig(
        d_model=mc["d_model"],
        n_heads=mc["n_heads"],
        n_layers=mc["n_layers"],
        vocab_size=mc["vocab_size"],
        max_seq_len=mc["max_seq_len"],
        apply_lora=mc.get("apply_lora", False),
        lora_rank=mc.get("lora_rank", 4),
        lora_alpha=mc.get("lora_alpha", 8.0),
    )
    policy = DecoderOnlyLM(mcfg).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    return policy, ckpt


# ================================================================
# 4. 主函数
# ================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 14: PPO 训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--k-epochs", type=int, default=2,
                        help="每个 rollout batch 的 PPO 内部更新轮数")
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
    # 默认复用 step11 SFT checkpoint（若存在），避免用随机模型做 RL 演示
    sft_ckpt = args.sft_checkpoint
    if sft_ckpt is None:
        default_ckpt = Path(__file__).parent.parent / "step11" / "checkpoints" / "latest.pt"
        if default_ckpt.exists():
            sft_ckpt = str(default_ckpt)
            print(f"[PPO] 自动使用 SFT checkpoint: {sft_ckpt}")
    cfg = PPOConfig(
        steps=args.steps,
        batch_prompts=args.batch_prompts,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        clip_eps=args.clip,
        kl_coef=args.kl_coef,
        reward=args.reward,
        device=args.device,
        seed=args.seed,
        sft_checkpoint=sft_ckpt,
        out_dir=args.out,
        checkpoint_dir=args.checkpoint_dir,
    )

    # 加载 tokenizer 和 prompts
    tokenizer = SimpleTokenizer()
    all_prompts: list[str] = []
    all_chosen: list[str] = []
    with open(PREF_DATA, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                all_prompts.append(rec["prompt"])
                all_chosen.append(rec.get("chosen", ""))
            except (json.JSONDecodeError, KeyError):
                continue

    texts = all_prompts + all_chosen
    tokenizer.train_char_level(texts)
    print(f"[PPO] Tokenizer vocab_size={tokenizer.vocab_size_actual()}, prompts={len(all_prompts)}")

    trainer = PPOTrainer(cfg, tokenizer, all_prompts)
    results = trainer.train()
    trainer.save_results()

    # 打印最终统计
    if trainer.log_data:
        last = trainer.log_data[-1]
        first = trainer.log_data[0]
        print(f"\n=== PPO 最终统计 ===")
        print(f"  初始 mean_reward: {first['mean_reward']:.4f}")
        print(f"  最终 mean_reward: {last['mean_reward']:.4f}")
        print(f"  最终 approx_kl:   {last['approx_kl']:.4f}")
        print(f"  最终 entropy:     {last['entropy']:.4f}")
        print(f"  总耗时:           {results['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
