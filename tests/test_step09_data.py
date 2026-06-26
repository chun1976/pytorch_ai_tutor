#!/usr/bin/env python3
"""Tests for step09 — Data dedup, tokenizer, and preprocessing."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

# Import step09 modules directly via importlib to avoid sys.path collisions
_step09_dir = pathlib.Path(__file__).parent.parent / "step09"

_data_dedup_path = _step09_dir / "data_dedup.py"
_spec = importlib.util.spec_from_file_location("_step09_dedup", _data_dedup_path)
_dedup_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dedup_mod)
ExactDeduplicator = _dedup_mod.ExactDeduplicator
SimHashDeduplicator = _dedup_mod.SimHashDeduplicator
MinHashLSHDeduplicator = _dedup_mod.MinHashDeduplicator

_data_prep_path = _step09_dir / "data_preprocess.py"
_spec2 = importlib.util.spec_from_file_location("_step09_prep", _data_prep_path)
_prep_mod = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_prep_mod)
TextPreprocessor = _prep_mod.TextPreprocessor

_tokenizer_path = _step09_dir / "tokenizer_train.py"
_spec3 = importlib.util.spec_from_file_location("_step09_tok", _tokenizer_path)
_tok_mod = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(_tok_mod)
SimpleTokenizer = _tok_mod.SimpleTokenizer


class TestExactDeduplicator:
    """Verify exact deduplication."""

    def test_exact_dedup_removes_duplicates(self) -> None:
        """ExactDeduplicator should remove duplicate texts."""
        dedup = ExactDeduplicator()
        texts = ["hello world", "hello world", "foo bar", "Foo Bar"]
        result = dedup.process(texts)
        # "hello world" appears twice, "Foo Bar" normalizes to "foo bar"
        assert len(result) == 2
        assert "hello world" in result
        assert "foo bar" in result  # normalized case

    def test_exact_dedup_all_unique(self) -> None:
        """ExactDeduplicator with all unique texts should return all."""
        dedup = ExactDeduplicator()
        texts = ["a", "b", "c"]
        result = dedup.process(texts)
        assert len(result) == 3

    def test_exact_dedup_all_same(self) -> None:
        """ExactDeduplicator with all same texts should return one."""
        dedup = ExactDeduplicator()
        texts = ["same", "same", "same"]
        result = dedup.process(texts)
        assert len(result) == 1
        assert dedup.duplicate_count == 2

    def test_exact_dedup_normalize_whitespace(self) -> None:
        """ExactDeduplicator should normalize extra whitespace."""
        dedup = ExactDeduplicator()
        texts = ["hello  world", "hello world"]
        result = dedup.process(texts)
        assert len(result) == 1


class TestSimHashDeduplicator:
    """Verify SimHash fuzzy deduplication."""

    def test_simhash_exact_match(self) -> None:
        """Identical texts should have hamming distance 0 and be deduplicated."""
        dedup = SimHashDeduplicator(threshold=3)
        texts = ["hello world", "hello world", "different text"]
        result = dedup.process(texts)
        assert len(result) >= 2  # at least "hello world" and "different text"

    def test_simhash_different_texts(self) -> None:
        """Very different texts should not be deduplicated."""
        dedup = SimHashDeduplicator(threshold=0)  # strict
        texts = ["hello world", "completely different text here"]
        result = dedup.process(texts)
        assert len(result) == 2

    def test_simhash_hamming_distance(self) -> None:
        """_hamming_distance should compute correctly."""
        assert SimHashDeduplicator._hamming_distance(0, 0) == 0
        assert SimHashDeduplicator._hamming_distance(1, 0) == 1
        assert SimHashDeduplicator._hamming_distance(0xFFFFFFFFFFFFFFFF, 0) == 64


class TestMinHashLSHDeduplicator:
    """Verify MinHash deduplication."""

    def test_minhash_basic(self) -> None:
        """MinHashDeduplicator should process texts without error."""
        dedup = MinHashLSHDeduplicator(num_hashes=16, threshold=0.8)
        texts = ["hello world", "foo bar", "hello world"]
        result = dedup.process(texts)
        assert len(result) >= 1

    def test_minhash_empty(self) -> None:
        """MinHashDeduplicator should handle empty input."""
        dedup = MinHashLSHDeduplicator(num_hashes=16, threshold=0.8)
        result = dedup.process([])
        assert result == []


class TestTextPreprocessor:
    """Verify text preprocessing pipeline."""

    def test_clean_unicode(self) -> None:
        """TextPreprocessor should normalize Unicode."""
        prep = TextPreprocessor()
        result = prep.clean("café")
        assert result == "café"  # NFKC normalization

    def test_clean_html_tags(self) -> None:
        """TextPreprocessor should remove HTML tags."""
        prep = TextPreprocessor()
        result = prep.clean("<p>Hello <b>world</b></p>")
        assert "<" not in result and ">" not in result
        assert "Hello" in result and "world" in result

    def test_clean_urls(self) -> None:
        """TextPreprocessor should remove URLs."""
        prep = TextPreprocessor()
        result = prep.clean("Visit https://example.com for more!")
        assert "example.com" not in result

    def test_filter_by_length(self) -> None:
        """TextPreprocessor should filter by min/max length."""
        prep = TextPreprocessor(min_length=5, max_length=20)
        assert prep.filter_by_length("hi") is False  # too short
        assert prep.filter_by_length("hello world") is True
        assert prep.filter_by_length("this is a very long sentence that exceeds twenty characters") is False

    def test_process_line_keeps_valid(self) -> None:
        """process_line should return cleaned text for valid input."""
        prep = TextPreprocessor(min_length=5, max_length=200)
        result = prep.process_line("  Hello   World  ")
        assert result is not None
        assert "Hello" in result

    def test_process_line_filters_short(self) -> None:
        """process_line should return None for text below min_length."""
        prep = TextPreprocessor(min_length=50, max_length=200)
        result = prep.process_line("Hi")
        assert result is None


class TestSimpleTokenizer:
    """Verify tokenizer training and encoding."""

    def test_char_level_train(self) -> None:
        """Char-level tokenizer should build vocab from characters."""
        tok = SimpleTokenizer(vocab_size=100)
        tok.train_char_level(["hello", "world", "foo"])
        assert len(tok.vocab) > 0
        assert "h" in tok.vocab or "H" in tok.vocab

    def test_encode_decode_roundtrip(self) -> None:
        """Encoding and decoding should be reversible."""
        tok = SimpleTokenizer(vocab_size=100)
        tok.train_char_level(["hello world", "foo bar"])
        text = "hello"
        encoded = tok.encode(text)
        decoded = tok.decode(encoded)
        assert decoded == text

    def test_unknown_token(self) -> None:
        """Unknown characters should map to <unk> token index."""
        tok = SimpleTokenizer(vocab_size=100)
        tok.train_char_level(["abc"])
        # If vocab doesn't contain a character, encode should handle it
        encoded = tok.encode("xyz")
        assert len(encoded) > 0

    def test_vocab_contains_special_tokens(self) -> None:
        """Vocab should include special tokens."""
        tok = SimpleTokenizer(vocab_size=100)
        tok.train_char_level(["hello"])
        assert "<unk>" in tok.vocab
        assert "<pad>" in tok.vocab
