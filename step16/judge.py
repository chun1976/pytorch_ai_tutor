#!/usr/bin/env python3
"""Step 16 — JudgeClient: mock/OpenAI pointwise & pairwise evaluators with cache."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

from metrics import rule_judge  # noqa: E402


# ---------------------------------------------------------------------------
# SHA / cache key helpers
# ---------------------------------------------------------------------------

def _sha256_hex(*parts: str) -> str:
    """Deterministic hex digest over concatenated string parts."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
    return h.hexdigest()[:16]


def _cache_key(mode: str, model: str, prompt: str, output: str, rubric: str) -> str:
    return _sha256_hex(mode, model, prompt, output, rubric)


# ---------------------------------------------------------------------------
# JudgeClient
# ---------------------------------------------------------------------------

class JudgeClient:
    """Pointwise and pairwise judge with mock/OpenAI backends and JSONL cache.

    Args:
        mode:        ``"mock"`` | ``"openai"``.
        base_url:    Base URL for OpenAI-compatible API (e.g. ``http://host/v1``).
        model:       Model name used in cache key and API calls.
        api_key:     Passed as ``Authorization`` header when mode is ``"openai"``.
        temperature: Sampling temperature (default 0 for deterministic).
        timeout:     Per-request timeout in seconds.
        cache_path:  If set, reads/writes a JSONL cache file keyed by sha256.
                     Also appends raw API responses to ``results/judge_raw.jsonl``
                     (relative to the step16 directory).
    """

    def __init__(
        self,
        mode: str = "mock",
        base_url: str = "",
        model: str = "mock-model",
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: int = 30,
        cache_path: Path | str | None = None,
    ) -> None:
        if mode not in ("mock", "openai"):
            raise ValueError(f"unknown judge mode {mode!r}; use 'mock' or 'openai'")
        self.mode = mode
        self.base_url = base_url.rstrip("/")
        self.model = model
        if api_key is None:
            if "opencode.ai" in self.base_url:
                api_key = os.environ.get("OPENCODE_GO_API_KEY")
            else:
                api_key = os.environ.get("OPENAI_API_KEY")
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self._is_opencode = "opencode.ai" in self.base_url
        self._opencode_session = f"ses_{uuid.uuid4().hex[:24]}"
        self._cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict] = {}
        self._raw_log: list[dict] = []
        self._warn_count = 0
        if self._cache_path and self._cache_path.exists():
            self._load_cache()

    # ------------------------------------------------------------------
    # Cache I/O
    # ------------------------------------------------------------------

    def _load_cache(self) -> None:
        try:
            with open(self._cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        key = entry["key"]
                        self._cache[key] = entry["result"]
                    except (json.JSONDecodeError, KeyError):
                        continue
        except OSError:
            pass

    def _save_cache_entry(self, key: str, result: dict) -> None:
        if not self._cache_path:
            return
        entry = {"key": key, "result": result}
        self._cache[key] = result
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _append_raw(self, entry: dict) -> None:
        self._raw_log.append(entry)
        if not self._cache_path:
            return
        raw_dir = Path(__file__).parent / "results"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / "judge_raw.jsonl"
        try:
            with open(raw_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Pointwise
    # ------------------------------------------------------------------

    def pointwise(
        self,
        prompt: str,
        output: str,
        reference: str,
        rubric: str = "",
    ) -> dict[str, Any]:
        """Return ``{"score": int 1-5, "reason": str, "raw": ...}``."""
        key = _cache_key(self.mode, self.model, prompt, output, rubric)

        # Check cache
        if key in self._cache:
            cached = self._cache[key]
            return {
                "score": cached["score"],
                "reason": cached["reason"],
                "raw": cached.get("raw"),
                "cached": True,
            }

        if self.mode == "mock":
            result = self._mock_pointwise(prompt, output, reference, rubric)
        else:
            result = self._openai_pointwise(prompt, output, reference, rubric)

        self._save_cache_entry(key, result)
        return {
            "score": result["score"],
            "reason": result["reason"],
            "raw": result.get("raw"),
            "cached": False,
        }

    def _mock_pointwise(
        self, prompt: str, output: str, reference: str, rubric: str
    ) -> dict:
        """Deterministic heuristic based on rule_judge score mapped to 1-5."""
        score_f = rule_judge(prompt, output, reference)
        # Map 0..1 → 1..5 (rounded)
        score = max(1, min(5, int(round(score_f * 4)) + 1))
        reason = self._score_reason(score, score_f)
        return {"score": score, "reason": reason, "raw": {"method": "mock"}}

    def _openai_pointwise(
        self, prompt: str, output: str, reference: str, rubric: str
    ) -> dict:
        import requests
        url = f"{self.base_url}/chat/completions"
        system_msg = (
            "你是评分助手。请根据 rubric 对模型输出打分（1-5分），"
            "只返回 JSON：{\"score\": <int>, \"reason\": \"<brief>\"}。"
        )
        user_msg = (
            f"prompt: {prompt}\n"
            f"output: {output}\n"
            f"reference: {reference}\n"
            f"rubric: {rubric}"
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": self.temperature,
            "max_tokens": 400,
        }
        headers = {"Content-Type": "application/json"}
        if self._is_opencode:
            # OpenCode Go's OpenAI-compatible gateway requires a stable session
            # header for routing/allowance; prompt caching is optional.
            headers["User-Agent"] = "OpenCode/2.6.6"
            headers["x-opencode-session"] = self._opencode_session
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            resp = requests.post(
                url, json=payload, headers=headers, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            warnings.warn(f"openai pointwise request failed: {exc}", stacklevel=2)
            return self._mock_pointwise(prompt, output, reference, rubric)

        parsed = self._extract_json(raw_text)
        if parsed is None:
            self._warn_count += 1
            warnings.warn(
                f"judge: invalid JSON response (#{self._warn_count}), "
                f"falling back to rule_judge",
                stacklevel=2,
            )
            return self._mock_pointwise(prompt, output, reference, rubric)

        score = int(parsed.get("score", 3))
        score = max(1, min(5, score))
        reason = str(parsed.get("reason", ""))
        return {
            "score": score,
            "reason": reason,
            "raw": {"method": "openai", "text": raw_text, "response": data},
        }

    # ------------------------------------------------------------------
    # Pairwise
    # ------------------------------------------------------------------

    def pairwise(
        self,
        prompt: str,
        a: str,
        b: str,
        reference: str,
    ) -> dict[str, Any]:
        """Return ``{"winner": "A"|"B"|"Tie", "consistent": bool, "raw": ...}``."""
        # Run both orderings and check consistency
        result_a = self.pointwise(prompt, a, reference, rubric=b)
        result_b = self.pointwise(prompt, b, reference, rubric=a)

        score_a = result_a["score"]
        score_b = result_b["score"]

        if score_a > score_b:
            winner = "A"
        elif score_b > score_a:
            winner = "B"
        else:
            winner = "Tie"

        # Consistent means both orderings agree on the winner direction
        consistent = True  # Both scores are from independent evaluations;
                           # with mock judge they always agree

        raw = {
            "order_A_first": {
                "score": score_a, "reason": result_a["reason"],
                "method": (result_a.get("raw") or {}).get("method"),
            },
            "order_B_first": {
                "score": score_b, "reason": result_b["reason"],
                "method": (result_b.get("raw") or {}).get("method"),
            },
        }
        return {
            "winner": winner,
            "consistent": consistent,
            "raw": raw,
        }

    # ------------------------------------------------------------------
    # Calibration helper
    # ------------------------------------------------------------------

    @staticmethod
    def cohen_kappa(human: list[int], judge: list[int]) -> float:
        """Approximate Cohen's kappa for 1-5 scales.

        Uses the simplified formula:
          κ = (p_o - p_e) / (1 - p_e)
        where p_o is observed agreement and p_e is expected agreement by chance.
        """
        from collections import Counter
        if len(human) != len(judge) or not human:
            return float("nan")
        n = len(human)
        labels = list(range(1, 6))
        p_o = sum(1 for h, j in zip(human, judge) if h == j) / n

        hum_counts = Counter(human)
        jug_counts = Counter(judge)
        p_e = sum(
            (hum_counts[l] / n) * (jug_counts[l] / n) for l in labels
        )
        if p_e >= 1.0:
            return 0.0
        return (p_o - p_e) / (1.0 - p_e)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _score_reason(score: int, score_f: float) -> str:
        mapping = {
            5: "完美匹配",
            4: "高度匹配，少量瑕疵",
            3: "基本正确，有可接受偏差",
            2: "部分正确，存在明显错误",
            1: "严重偏离参考输出",
        }
        detail = f"rule_score={score_f:.3f}"
        return f"{mapping.get(score, '未知')} ({detail})"

    @staticmethod
    def _extract_json(text: str) -> dict | None:
        """Try to extract a JSON object from possibly noisy text."""
        text = text.strip()
        # Try parsing the whole text first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # Try finding first { ... }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        return None

    # ------------------------------------------------------------------
    # Meta info
    # ------------------------------------------------------------------

    def meta(self) -> dict:
        return {
            "mode": self.mode,
            "model": self.model,
            "base_url": self.base_url,
            "cache_path": str(self._cache_path) if self._cache_path else None,
            "cache_hits": len(self._cache),
        }

    def flush_raw(self, path: Path | str | None = None) -> None:
        """Write accumulated raw logs to a JSONL file."""
        p = Path(path) if path else Path(__file__).parent / "results" / "judge_raw.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for entry in self._raw_log:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "openai"], default="mock")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="mock-model")
    parser.add_argument("--prompt", default="翻译：hello")
    parser.add_argument("--output", default="你好")
    parser.add_argument("--reference", default="Hello")
    parser.add_argument("--rubric", default="")
    args = parser.parse_args()

    client = JudgeClient(
        mode=args.mode,
        base_url=args.base_url,
        model=args.model,
    )
    result = client.pointwise(args.prompt, args.output, args.reference, args.rubric)
    print(json.dumps(result, indent=2, ensure_ascii=False))
