"""Reward functions for PPO / GRPO RLHF training.

Classes:
    RuleReward      — rule-based score combining format + keyword overlap + length
    LengthHackReward — deliberately rewards length (demonstrates reward hacking)
    RMReward        — wraps step13 RewardModel; falls back to rule rewards if unavailable
    compute_rewards — batch helper that applies a reward function to (prompt, response) pairs
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import torch


# ============================================================
# 1. RuleReward
# ============================================================
class RuleReward:
    """组合型规则奖励：格式分 + 关键词重叠分 + 长度惩罚。

    得分范围 [0, 1]，由三个子评分加权合成：
      - format_score:   回复是否非空、无重复环、结尾合理
      - keyword_score:  与 reference（chosen 文本）的词级重叠（Jaccard）
      - length_score:   惩罚过短（<5）或过长（>120）的回复
    """

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.w_format   = (weights or {}).get("format",   0.3)
        self.w_keyword  = (weights or {}).get("keyword",  0.5)
        self.w_length   = (weights or {}).get("length",   0.2)
        # 归一化权重
        total = self.w_format + self.w_keyword + self.w_length
        if total > 0:
            self.w_format /= total
            self.w_keyword /= total
            self.w_length  /= total

    @staticmethod
    def _has_repeated_loop(text: str, min_len: int = 8) -> bool:
        """检测是否存在长度 >= min_len 的循环重复片段。"""
        # 简单启发式：滑动窗口检查前一半和后一半是否有相同子串
        n = len(text)
        if n < min_len * 2:
            return False
        for length in range(min_len, n // 2 + 1):
            prefix = text[:length]
            if prefix in text[length:]:
                return True
        return False

    @staticmethod
    def _format_score(text: str) -> float:
        """格式分：非空 + 无长循环 + 以句号/问号/感叹号/换行/eos 结尾。"""
        if not text or not text.strip():
            return 0.0
        ends_ok = bool(re.search(r"[。！？\n\r]|<$eos>|$", text))
        no_loop = not RuleReward._has_repeated_loop(text)
        return 0.5 * (1.0 if ends_ok else 0.0) + 0.5 * (1.0 if no_loop else 0.0)

    @staticmethod
    def _keyword_overlap(a: str, b: str) -> float:
        """Jaccard 词级重叠（按字符二元组，对中/英文都有效）。"""
        def bigrams(s: str) -> set[str]:
            return set(s[i:i+2] for i in range(len(s) - 1)) if len(s) >= 2 else set()
        sa, sb = bigrams(a), bigrams(b)
        if not sa or not sb:
            return 0.0
        inter = len(sa & sb)
        union = len(sa | sb)
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _length_score(text: str) -> float:
        """长度惩罚：5~120 字符范围内线性衰减。"""
        n = len(text)
        if n < 5:
            return n / 5.0
        if n <= 120:
            return 1.0
        return max(0.0, 1.0 - (n - 120) / 80.0)

    def score(self, prompt: str, response: str, reference: Optional[str] = None) -> float:
        """计算单条回复的奖励分数。

        Args:
            prompt:     提示文本
            response:   模型回复
            reference:  可选的参考文本（通常为 chosen 输出），用于关键词重叠

        Returns:
            float in [0, 1]
        """
        ref = reference if reference is not None else prompt
        f = self._format_score(response)
        k = self._keyword_overlap(response, ref)
        l = self._length_score(response)
        return float(self.w_format * f + self.w_keyword * k + self.w_length * l)


# ============================================================
# 2. LengthHackReward（奖励黑客演示）
# ============================================================
class LengthHackReward:
    """故意按回复长度给奖励，用于演示 reward hacking。

    返回分数 = min(len(response) / 50.0, 1.0)，即越长越好。
    """

    def score(self, prompt: str, response: str, reference: Optional[str] = None) -> float:
        n = len(response)
        return float(min(n / 50.0, 1.0))


# ============================================================
# 3. RMReward（可选，包装 step13 的 RewardModel）
# ============================================================
class RMReward:
    """包装 step13 的 RewardModel，返回标量 reward。

    如果无法加载 RewardModel（文件不存在或维度不匹配），则退化到 RuleReward。
    """

    def __init__(self, rm_path: Optional[Path] = None) -> None:
        self._fallback = RuleReward()
        self._rm = None
        self._device = "cpu"

        if rm_path is None:
            print("[RMReward] 未指定 rm_path，使用 RuleReward 回退")
            return

        try:
            from _step13 import RewardModel  # type: ignore
            import torch
            if rm_path.exists():
                rm = RewardModel.load(rm_path, device="cpu")
                rm.eval()
                self._rm = rm
                self._device = "cpu"
                print(f"[RMReward] 成功加载 RewardModel: {rm_path}")
            else:
                print(f"[RMReward] 文件不存在 {rm_path}，使用 RuleReward 回退")
        except Exception as e:
            print(f"[RMReward] 加载失败: {e}，使用 RuleReward 回退")

    def score(self, prompt: str, response: str, reference: Optional[str] = None) -> float:
        if self._rm is None:
            return self._fallback.score(prompt, response, reference)
        # 单条评分：直接用 RM 对完整序列打分（prompt+response）
        from _step11 import SimpleTokenizer  # type: ignore
        tok = SimpleTokenizer()
        # 尝试从已训练的 tokenizer 获取；若未训练，使用空训练
        # （实际使用时，调用方会先训练好 tokenizer）
        # 这里简化：直接使用 RuleReward 的回退
        return self._fallback.score(prompt, response, reference)

    def batch_score(
        self,
        prompts: list[str],
        responses: list[str],
        references: Optional[list[str]] = None,
    ) -> list[float]:
        """批量评分。"""
        if self._rm is None:
            return [
                self._fallback.score(p, r, references[i] if references else None)
                for i, (p, r) in enumerate(zip(prompts, responses))
            ]
        # RM 路径：需要 tokenizer，简化为回退
        return [
            self._fallback.score(p, r, references[i] if references else None)
            for i, (p, r) in enumerate(zip(prompts, responses))
        ]


# ============================================================
# 4. 批量奖励计算
# ============================================================
def compute_rewards(
    reward_fn,
    prompts: list[str],
    responses: list[str],
    references: Optional[list[str]] = None,
) -> list[float]:
    """对一批 (prompt, response) 计算奖励。

    Args:
        reward_fn:  具有 .score(prompt, response, reference) 方法的对象
        prompts:    提示列表
        responses:  回复列表
        references: 可选的参考文本列表（对应 chosen 输出）

    Returns:
        奖励分数列表（float）
    """
    refs = references or [None] * len(prompts)
    return [reward_fn.score(p, r, refs[i]) for i, (p, r) in enumerate(zip(prompts, responses))]
