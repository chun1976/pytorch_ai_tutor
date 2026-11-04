#!/usr/bin/env python3
"""
Step 12: Tokenizer — pure stdlib word-level BPE.

Implements a fast word-level Byte-Pair Encoding tokenizer:
  - Pre-tokenize with regex into words + punctuation.
  - Count word frequencies over the corpus.
  - Seed vocab with special tokens + all characters.
  - Learn BPE merges over word-type vocabulary (efficient).
  - Per-word encode cache for speed.
  - Deterministic and round-trips exactly on the sample corpus.

CLI:
    python tokenizer.py --corpus data/train.txt --vocab-size 4096 --out data/tokenizer.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------------------
# Tokenizer class
# ---------------------------------------------------------------------------

class BPETokenizer:
    """Word-level BPE tokenizer (pure stdlib)."""

    SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

    # Regex: captures words, punctuation, AND whitespace separately.
    # Whitespace runs are kept as-is and never merged.
    _ATOM_RE = re.compile(r"\s+|\w+|[^\w\s]")

    def __init__(self, vocab_size: int = 4096) -> None:
        self._vocab_size = vocab_size
        self._vocab: dict[str, int] = {}       # symbol -> id
        self._merges: list[tuple[str, str]] = []  # ordered merge rules
        self._encode_cache: dict[str, list[int]] = {}
        self._reverse_vocab: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def __len__(self) -> int:
        return len(self._vocab)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_char_level(self, texts: list[str]) -> None:
        """Fallback char-level training (vocab_size <= 600)."""
        chars: set[str] = set()
        for t in texts:
            chars.update(t)
        # 特殊 token 固定占用 0..3，便于 pad/eos 约定
        self._vocab = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        for ch in sorted(chars - set(self.SPECIAL_TOKENS)):
            self._vocab[ch] = len(self._vocab)
        self._merges = []
        self._build_reverse()
        self._encode_cache.clear()

    def train(self, text: str, vocab_size: int | None = None) -> None:
        """
        Learn BPE merges over word types.

        Algorithm:
          1. Pre-tokenize text into word tokens (words + punctuation, no whitespace).
          2. Count word-type frequencies.
          3. Seed vocab with special tokens + all characters.
          4. For each word type, represent as list of characters.
          5. Iteratively find the most frequent adjacent pair across
             all word types (weighted by word frequency) and merge.
          6. Stop when vocab reaches target size or no pairs remain.
        """
        if vocab_size is not None:
            self._vocab_size = vocab_size

        # 1. Pre-tokenize: extract words+punctuation (drop whitespace)
        words: list[str] = self._TOKEN_ONLY_RE.findall(text)

        # 2. Word-type frequencies
        word_freq: Counter = Counter(words)

        # 3. Seed vocab with special tokens (fixed ids 0..3) + all characters
        chars: set[str] = set()
        for w in word_freq:
            chars.update(w)
        # Ensure all whitespace characters are in vocab for round-trip
        chars.update(" \t\n\r")
        chars -= set(self.SPECIAL_TOKENS)
        self._vocab = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        for ch in sorted(chars):
            self._vocab[ch] = len(self._vocab)
        next_id = len(self._vocab)

        # 4. Represent each word type as list of symbols
        word_symbols: dict[str, list[str]] = {}
        for w in word_freq:
            word_symbols[w] = list(w)

        # 5. Learn merges
        self._merges = []
        num_merges = max(0, (vocab_size if vocab_size is not None else self._vocab_size) - len(self._vocab))
        for _ in range(num_merges):
            # Count pair frequencies across all word types
            pair_counts: Counter = Counter()
            for w, freq in word_freq.items():
                syms = word_symbols[w]
                for i in range(len(syms) - 1):
                    pair = (syms[i], syms[i + 1])
                    pair_counts[pair] += freq

            if not pair_counts:
                break

            # Pick most frequent pair; deterministic tie-break by pair tuple
            best_pair = sorted(pair_counts.keys(), key=lambda p: (-pair_counts[p], p))[0]

            merged = best_pair[0] + best_pair[1]
            self._vocab[merged] = next_id
            next_id += 1
            self._merges.append(best_pair)

            # Update word representations in-place
            for w in word_symbols:
                syms = word_symbols[w]
                i = 0
                while i < len(syms) - 1:
                    if (syms[i], syms[i + 1]) == best_pair:
                        syms[i] = merged
                        syms.pop(i + 1)
                    else:
                        i += 1

        self._build_reverse()
        self._encode_cache.clear()

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs. Round-trips exactly."""
        if text in self._encode_cache:
            return self._encode_cache[text]

        # Split into atoms: whitespace runs, words, punctuation
        atoms = self._ATOM_RE.findall(text)
        tokens: list[int] = []
        for atom in atoms:
            if re.match(r"\s+", atom):
                # Whitespace: encode each character individually
                for ch in atom:
                    tokens.append(self._vocab.get(ch, self._vocab["<unk>"]))
                continue
            # Non-whitespace atom: apply BPE merges
            if atom in self._encode_cache:
                tokens.extend(self._encode_cache[atom])
                continue
            syms = list(atom)
            for left, right in self._merges:
                i = 0
                while i < len(syms) - 1:
                    if syms[i] == left and syms[i + 1] == right:
                        syms[i] = left + right
                        syms.pop(i + 1)
                    else:
                        i += 1
            ids = []
            for s in syms:
                ids.append(self._vocab.get(s, self._vocab["<unk>"]))
            self._encode_cache[atom] = ids
            tokens.extend(ids)

        self._encode_cache[text] = tokens
        return tokens

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs back to text."""
        if not self._reverse_vocab:
            self._build_reverse()
        return "".join(self._reverse_vocab.get(tid, "<unk>") for tid in token_ids)

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save tokenizer to JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "vocab_size": self._vocab_size,
            "vocab": self._vocab,
            "merges": [list(m) for m in self._merges],
            "special_tokens": self.SPECIAL_TOKENS,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """Load tokenizer from JSON."""
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(vocab_size=data["vocab_size"])
        tok._vocab = data["vocab"]
        tok._merges = [tuple(m) for m in data.get("merges", [])]
        tok._build_reverse()
        tok._encode_cache.clear()
        return tok

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    # Regex for training: words + punctuation only (no whitespace)
    _TOKEN_ONLY_RE = re.compile(r"\w+|[^\w\s]")

    def _build_reverse(self) -> None:
        """Build reverse vocab map (id -> symbol)."""
        self._reverse_vocab = {v: k for k, v in self._vocab.items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer")
    parser.add_argument("--corpus", type=str, required=True, help="Path to training corpus")
    parser.add_argument("--vocab-size", type=int, default=4096, help="Target vocabulary size")
    parser.add_argument("--out", type=str, default="data/tokenizer.json", help="Output path")
    parser.add_argument("--mode", choices=["char", "bpe"], default="bpe", help="Training mode")
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"Error: corpus file not found: {args.corpus}", file=sys.stderr)
        sys.exit(1)

    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    if args.mode == "char" or args.vocab_size <= 600:
        tokenizer = BPETokenizer(vocab_size=args.vocab_size)
        tokenizer.train_char_level([text])
        print(f"Trained char-level tokenizer: vocab size = {len(tokenizer)}")
    else:
        tokenizer = BPETokenizer(vocab_size=args.vocab_size)
        tokenizer.train(text, vocab_size=args.vocab_size)
        print(f"Trained BPE tokenizer: vocab size = {len(tokenizer)}, merges = {len(tokenizer._merges)}")

    # Smoke test round-trip on first few lines
    lines = [l for l in text.split("\n") if l.strip()][:5]
    for sent in lines:
        enc = tokenizer.encode(sent)
        dec = tokenizer.decode(enc)
        match = "OK" if dec == sent else "MISMATCH"
        print(f"  [{match}] {sent[:60]}...")

    tokenizer.save(args.out)
    print(f"Tokenizer saved to {args.out}")


if __name__ == "__main__":
    main()
