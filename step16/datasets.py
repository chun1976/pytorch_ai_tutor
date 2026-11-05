#!/usr/bin/env python3
"""Step 16 — Datasets: Sample schema, PPL holdout loader, deterministic task set."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP11_DIR = _PROJECT_ROOT / "step11"
_ALPACA_PATH = _STEP11_DIR / "data" / "alpaca_style.jsonl"


# ---------------------------------------------------------------------------
# 1. Sample dataclass
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    """Unified evaluation sample."""

    prompt: str
    response: str
    reference: str
    task: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sample":
        return cls(
            prompt=d["prompt"],
            response=d["response"],
            reference=d["reference"],
            task=d["task"],
            meta=d.get("meta", {}),
        )

    def to_jsonl_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_jsonl_line(cls, line: str) -> "Sample":
        return cls.from_dict(json.loads(line))


# ---------------------------------------------------------------------------
# 2. Load PPL samples from step11 alpaca_style.jsonl
# ---------------------------------------------------------------------------

def _load_instruction_samples(path: Path) -> list[dict[str, str]]:
    """Read JSONL and return list of {instruction, input, output} dicts."""
    samples: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            instruction = data.get("instruction", "")
            input_text = data.get("input", "")
            output = data.get("output", "")
            if instruction or output:
                samples.append({
                    "instruction": instruction,
                    "input": input_text,
                    "output": output,
                })
    return samples


def _build_prompt(instruction: str, input_text: str) -> str:
    """Reproduce InstructionSample.prompt template exactly.

    Mirrors step11's InstructionSample.prompt property:
      - if input is non-empty:  f"{instruction}\\n\\n输入：{input}\\n\\n输出："
      - else:                   f"{instruction}\\n\\n输出："
    """
    if input_text:
        return f"{instruction}\n\n输入：{input_text}\n\n输出："
    return f"{instruction}\n\n输出："


def load_ppl_samples(
    path: Path | str = _ALPACA_PATH,
    ratio: float = 0.1,
    seed: int = 42,
) -> list[Sample]:
    """Return deterministic last-``ratio`` holdout as ``Sample`` objects.

    *Deterministic holdout*: no shuffle (seed is recorded but not used for
    shuffling). The last ``ceil(n * ratio)`` samples are returned so that the
    training / evaluation split is always reproducible.
    """
    p = Path(path)
    raw = _load_instruction_samples(p)
    n = len(raw)
    if n == 0:
        return []
    n_eval = max(1, int(n * ratio))
    # last-n holdout — deterministic, no shuffle
    holdout = raw[-n_eval:]
    final: list[Sample] = []
    for i, item in enumerate(holdout):
        prompt = _build_prompt(item["instruction"], item["input"])
        final.append(Sample(
            prompt=prompt,
            response="",
            reference=item["output"],
            task="instruction",
            meta={"source": str(p), "raw_idx": n - n_eval + i},
        ))
    return final


# ---------------------------------------------------------------------------
# 3. Deterministic template task set
# ---------------------------------------------------------------------------

def _arithmetic_tasks() -> list[dict[str, str]]:
    return [
        {"instruction": "计算以下数学题", "input": "2 + 3 =", "output": "5"},
        {"instruction": "计算以下数学题", "input": "15 × 4 =", "output": "60"},
        {"instruction": "计算以下数学题", "input": "100 - 37 =", "output": "63"},
        {"instruction": "计算以下数学题", "input": "81 ÷ 9 =", "output": "9"},
        {"instruction": "计算以下数学题", "input": "2 的 10 次方 =", "output": "1024"},
        {"instruction": "计算以下数学题", "input": "1 + 2 + … + 10 =", "output": "55"},
        {"instruction": "计算以下数学题", "input": "√144 =", "output": "12"},
        {"instruction": "计算以下数学题", "input": "7 × 8 =", "output": "56"},
        {"instruction": "计算以下数学题", "input": "25 × 4 =", "output": "100"},
        {"instruction": "计算以下数学题", "input": "1000 ÷ 8 =", "output": "125"},
    ]


def _translation_tasks() -> list[dict[str, str]]:
    return [
        {"instruction": "将以下中文翻译成英文", "input": "你好", "output": "Hello"},
        {"instruction": "将以下中文翻译成英文", "input": "今天天气真好", "output": "The weather is really nice today."},
        {"instruction": "将以下英文翻译成中文", "input": "Hello world", "output": "你好世界"},
        {"instruction": "将以下英文翻译成中文", "input": "Machine learning is useful", "output": "机器学习很有用"},
        {"instruction": "将以下中文翻译成英文", "input": "我爱学习", "output": "I love learning."},
        {"instruction": "将以下中文翻译成英文", "input": "北京是中国的首都", "output": "Beijing is the capital of China."},
        {"instruction": "将以下英文翻译成中文", "input": "Artificial intelligence", "output": "人工智能"},
        {"instruction": "将以下英文翻译成中文", "input": "Deep learning", "output": "深度学习"},
        {"instruction": "将以下中文翻译成英文", "input": "谢谢", "output": "Thank you."},
        {"instruction": "将以下英文翻译成中文", "input": "Good morning", "output": "早上好"},
    ]


def _summary_tasks() -> list[dict[str, str]]:
    return [
        {
            "instruction": "总结以下段落",
            "input": "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。",
            "output": "AI是计算机科学分支，研究智能实质并制造类人智能机器。",
        },
        {
            "instruction": "总结以下段落",
            "input": "Python是一种广泛使用的解释型、高级和通用的编程语言。Python支持多种编程范式，包括面向对象、命令式、函数式和过程式编程。",
            "output": "Python是通用高级编程语言，支持多种编程范式。",
        },
        {"instruction": "总结以下段落", "input": " Transformer通过自注意力机制实现高效并行计算。", "output": "Transformer用自注意力实现并行计算。"},
        {"instruction": "总结以下段落", "input": "深度学习使用多层神经网络学习数据表示。", "output": "深度学习用多层神经网络学习表示。"},
        {"instruction": "总结以下段落", "input": "神经网络模仿人脑神经元结构。", "output": "神经网络模拟人脑神经元。"},
        {"instruction": "总结以下段落", "input": "梯度下降用于优化模型参数。", "output": "梯度下降优化模型参数。"},
        {"instruction": "总结以下段落", "input": "过拟合指模型在训练集表现好但在测试集表现差。", "output": "过拟合是训练好测试差的现象。"},
        {"instruction": "总结以下段落", "input": "正则化可以防止过拟合。", "output": "正则化防止过拟合。"},
        {"instruction": "总结以下段落", "input": "Dropout是常用的正则化技术。", "output": "Dropout是正则化技术。"},
        {"instruction": "总结以下段落", "input": "批归一化加速训练收敛。", "output": "批归一化加速训练。"},
    ]


def _extraction_tasks() -> list[dict[str, str]]:
    return [
        {"instruction": "提取以下文本中的名字", "input": "小明今年12岁", "output": "小明"},
        {"instruction": "提取以下文本中的数字", "input": "我有3只猫和2条狗", "output": "3, 2"},
        {"instruction": "提取以下文本中的日期", "input": "会议在2024年1月1日召开", "output": "2024年1月1日"},
        {"instruction": "提取以下文本中的地点", "input": "北京是中国的首都", "output": "北京"},
        {"instruction": "提取以下文本中的机构名", "input": "阿里巴巴是一家科技公司", "output": "阿里巴巴"},
        {"instruction": "提取以下文本中的金额", "input": "商品价格是100元", "output": "100元"},
        {"instruction": "提取以下文本中的时间", "input": "请在明天上午10点前回复", "output": "明天上午10点"},
        {"instruction": "提取以下文本中的 email", "input": "联系邮箱是 test@example.com", "output": "test@example.com"},
        {"instruction": "提取以下文本中的电话", "input": "电话是13800138000", "output": "13800138000"},
        {"instruction": "提取以下文本中的网址", "input": "访问 https://example.com 获取信息", "output": "https://example.com"},
    ]


def _classification_tasks() -> list[dict[str, str]]:
    return [
        {"instruction": "判断以下句子的情感", "input": "我非常开心", "output": "正面"},
        {"instruction": "判断以下句子的情感", "input": "这太糟糕了", "output": "负面"},
        {"instruction": "判断以下句子的情感", "input": "今天天气不错", "output": "正面"},
        {"instruction": "判断以下句子的情感", "input": "我很失望", "output": "负面"},
        {"instruction": "判断这段文本的类别", "input": "量子计算是一种新兴技术", "output": "科技"},
        {"instruction": "判断这段文本的类别", "input": "足球比赛今天开始", "output": "体育"},
        {"instruction": "判断这段文本的类别", "input": "股票市场价格上涨", "output": "财经"},
        {"instruction": "判断这段文本的类别", "input": "新款手机发布", "output": "科技"},
        {"instruction": "判断这段文本的类别", "input": "奥运会即将开幕", "output": "体育"},
        {"instruction": "判断这段文本的类别", "input": "中央银行降息", "output": "财经"},
    ]


_TASK_BUILDERS = [
    ("arithmetic", _arithmetic_tasks),
    ("translation", _translation_tasks),
    ("summary", _summary_tasks),
    ("extraction", _extraction_tasks),
    ("classification", _classification_tasks),
]


def build_task_set() -> list[Sample]:
    """Build a deterministic task set with >=10 samples per task type.

    Returns:
        list of Sample with empty response (to be filled by adapter).
    """
    samples: list[Sample] = []
    for task_name, builder in _TASK_BUILDERS:
        for item in builder():
            prompt = _build_prompt(item["instruction"], item["input"])
            samples.append(Sample(
                prompt=prompt,
                response="",
                reference=item["output"],
                task=task_name,
                meta={"source": "template"},
            ))
    return samples


def write_task_set(path: Path | str, samples: list[Sample] | None = None) -> Path:
    """Write task set to JSONL. Defaults to building from templates."""
    if samples is None:
        samples = build_task_set()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.to_jsonl_line() + "\n")
    return p


# ---------------------------------------------------------------------------
# 4. Hash utilities
# ---------------------------------------------------------------------------

def dataset_hash(samples: list[Sample]) -> str:
    """Deterministic SHA256 over canonical JSON of samples."""
    canonical = json.dumps(
        [s.to_dict() for s in samples],
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("step16/data/task_set.jsonl"))
    parser.add_argument("--alpaca", type=Path, default=_ALPACA_PATH)
    parser.add_argument("--ratio", type=float, default=0.1)
    args = parser.parse_args()

    print(f"[datasets] loading PPL samples from {args.alpaca} (ratio={args.ratio})")
    ppl = load_ppl_samples(args.alpaca, ratio=args.ratio)
    print(f"[datasets] PPL samples: {len(ppl)}")
    if ppl:
        print(f"  first prompt[:60] = {ppl[0].prompt[:60]!r}")

    tasks = build_task_set()
    print(f"[datasets] task set: {len(tasks)} samples, "
          f"{', '.join(f'{t}={sum(1 for s in tasks if s.task==t)}' for t, _ in _TASK_BUILDERS)}")
    hash_val = dataset_hash(tasks)
    print(f"[datasets] task_set hash: {hash_val}")

    write_task_set(args.out, tasks)
    print(f"[datasets] wrote {args.out}")
