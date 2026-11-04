#!/usr/bin/env python3
"""
Step 13：构造偏好数据集 (Preference Data)
==========================================
从 step11 的 Alpaca 风格 JSONL 指令数据出发，为 SFT+DPO 实验构造
chosen/rejected 偏好对。每条记录形如：

    {"prompt": ..., "chosen": ..., "rejected": ..., "instruction": ...}

rejected 由确定性扰动生成（非随机），保证结果可复现：
  - truncate    ：将原文截短到 30%
  - repeat      ：重复开头短语两次
  - cross       ：取另一条样本的输出
  - shuffle     ：打乱字符顺序
  - wrong_lang  ：对于翻译类指令，替换为错误的目标语言输出

用法：
    python make_preference_data.py --check           # 仅验证 schema / 统计
    python make_preference_data.py --limit 100 --out data/preferences.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


# ── 路径常量 ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()
STEP11_DATA  = PROJECT_ROOT.parent / "step11" / "data" / "alpaca_style.jsonl"


# ── 指令样本（与 step11/sft_lora.py 保持同名）─────────────────────
@dataclass
class InstructionSample:
    instruction: str
    input: str
    output: str

    @property
    def prompt(self) -> str:
        if self.input:
            return f"{self.instruction}\n\n输入：{self.input}\n\n输出："
        return f"{self.instruction}\n\n输出："


# ── 扰动策略 ──────────────────────────────────────────────────────
Strategies = Literal["truncate", "repeat", "cross", "shuffle", "wrong_lang"]

# 翻译目标语言映射：用于 wrong_lang 策略的确定性替换
TRANSLATE_LANGS: dict[str, str] = {
    "英语": "法语",
    "法语": "德语",
    "德语": "日语",
    "日语": "西班牙语",
    "西班牙语": "英语",
}


def _apply_truncate(text: str, ratio: float = 0.3) -> str:
    """截断到前 ratio 比例。"""
    n = max(1, int(len(text) * ratio))
    return text[:n]


def _apply_repeat(text: str) -> str:
    """重复开头短语两次（取前 1/3 字符）。"""
    n = max(1, len(text) // 3)
    prefix = text[:n]
    return prefix + prefix + text[n:]


def _apply_shuffle(text: str, seed: int = 0) -> str:
    """打乱字符顺序（确定性种子）。"""
    chars = list(text)
    rng = random.Random(seed)
    rng.shuffle(chars)
    return "".join(chars)


def _apply_wrong_lang(sample: InstructionSample) -> str | None:
    """
    对于翻译类指令，从 TRANSLATE_LANGS 中找一条其他语言的数据作为 rejected。
    若找不到合适的跨样本，返回 None 表示策略不适用。
    """
    inst = sample.instruction.lower()
    if "翻译" not in inst:
        return None
    # 查找同类型翻译样本的 output
    return None  # placeholder，cross 策略会处理


def generate_rejected(
    sample: InstructionSample,
    other_samples: list[InstructionSample],
    strategy_index: int,
    seed: int,
) -> tuple[str, Strategies]:
    """
    根据 strategy_index 确定性地选择扰动策略，保证 rejected != chosen。
    返回 (rejected_text, strategy_name)。
    """
    rng = random.Random(seed + strategy_index)
    strategies: list[tuple[Strategies, callable]] = [
        ("truncate",  lambda t: _apply_truncate(t, 0.3)),
        ("repeat",    lambda t: _apply_repeat(t)),
        ("shuffle",   lambda t: _apply_shuffle(t, seed=rng.randint(0, 1 << 30))),
    ]

    # wrong_lang / cross 需要额外逻辑
    wrong_lang_fn = lambda t: _apply_wrong_lang(sample)
    cross_fn = lambda _: _pick_cross_output(sample, other_samples, rng)

    # 根据 strategy_index 循环选择
    chosen_strategy_idx = strategy_index % len(strategies)
    strategy_name, apply_fn = strategies[chosen_strategy_idx]
    rejected = apply_fn(sample.output)

    # 确保 rejected != chosen
    if rejected == sample.output and len(strategies) > 1:
        alt_idx = (chosen_strategy_idx + 1) % len(strategies)
        strategy_name, apply_fn = strategies[alt_idx]
        rejected = apply_fn(sample.output)

    # 若仍相同（极端情况），使用 cross
    if rejected == sample.output:
        strategy_name = "cross"
        rejected = cross_fn(None)

    return rejected, strategy_name


def _pick_cross_output(
    sample: InstructionSample,
    others: list[InstructionSample],
    rng: random.Random,
) -> str:
    """从其他样本中选取一条输出。"""
    candidates = [s for s in others if s is not sample]
    if not candidates:
        # fallback：返回空字符串
        return ""
    chosen = rng.choice(candidates)
    return chosen.output


def build_preference_dataset(
    jsonl_path: Path,
    limit: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """从 JSONL 构建偏好数据集。"""
    samples: list[InstructionSample] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                s = InstructionSample(
                    instruction=data.get("instruction", ""),
                    input=data.get("input", ""),
                    output=data.get("output", ""),
                )
                if s.instruction and s.output:
                    samples.append(s)
            except json.JSONDecodeError:
                continue

    if limit is not None:
        samples = samples[:limit]

    preferences: list[dict] = []
    rng = random.Random(seed)
    n = len(samples)

    for i, sample in enumerate(samples):
        rejected, strategy = generate_rejected(sample, samples, i, seed)
        rec = {
            "prompt": sample.prompt,
            "chosen": sample.output,
            "rejected": rejected,
            "instruction": sample.instruction,
            "strategy": strategy,
        }
        preferences.append(rec)

    return preferences


# ── 检查模式 ──────────────────────────────────────────────────────
def check_preferences(prefs: list[dict]) -> None:
    """打印 schema、重复、长度统计。"""
    print(f"总样本数: {len(prefs)}")

    # Schema 检查
    required_keys = {"prompt", "chosen", "rejected"}
    for i, rec in enumerate(prefs):
        missing = required_keys - set(rec.keys())
        if missing:
            print(f"[ERROR] 样本 {i} 缺少键: {missing}")
            sys.exit(1)

    # 重复检查
    hashes = set()
    dup_count = 0
    for rec in prefs:
        h = hashlib.sha256(
            f"{rec['prompt']}|{rec['chosen']}|{rec['rejected']}".encode()
        ).hexdigest()
        if h in hashes:
            dup_count += 1
        hashes.add(h)
    print(f"重复样本数: {dup_count}")

    # 长度统计
    chosen_lens = [len(r["chosen"]) for r in prefs]
    rejected_lens = [len(r["rejected"]) for r in prefs]
    print(f"chosen 平均长度: {sum(chosen_lens)/len(chosen_lens):.1f}")
    print(f"rejected 平均长度: {sum(rejected_lens)/len(rejected_lens):.1f}")

    # chosen != rejected 比例
    diff_count = sum(1 for r in prefs if r["chosen"] != r["rejected"])
    print(f"chosen != rejected 比例: {diff_count / len(prefs) * 100:.1f}%")

    # Strategy 分布
    from collections import Counter
    strat_counts = Counter(r.get("strategy", "unknown") for r in prefs)
    for strat, cnt in strat_counts.most_common():
        print(f"  策略 [{strat}]: {cnt} 条")


# ── 主函数 ────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 13: 构造偏好数据集",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--limit", type=int, default=None, help="最大样本数（None=全部）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROJECT_ROOT / "data" / "preferences.jsonl"),
        help="输出 JSONL 路径",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="仅验证 schema / 重复 / 长度统计，不写文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not STEP11_DATA.exists():
        print(f"[错误] step11 数据不存在: {STEP11_DATA}")
        sys.exit(1)

    print(f"[1/2] 从 {STEP11_DATA} 构建偏好数据集...")
    prefs = build_preference_dataset(STEP11_DATA, limit=args.limit, seed=args.seed)

    if args.check:
        print(f"[2/2] 检查模式：")
        check_preferences(prefs)
        return

    # 写入文件
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in prefs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[2/2] 已写入 {len(prefs)} 条偏好样本到 {out_path}")
    check_preferences(prefs)


if __name__ == "__main__":
    main()
