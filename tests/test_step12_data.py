#!/usr/bin/env python3
"""Tests for step12 — corpus preparation and tokenizer."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile

import pytest

# Import step12 modules directly via importlib
_step12_dir = pathlib.Path(__file__).parent.parent / "step12"

# Import prepare_corpus functions
_prepare_path = _step12_dir / "prepare_corpus.py"
_spec_prep = importlib.util.spec_from_file_location("_step12_prep", _prepare_path)
_prep_mod = importlib.util.module_from_spec(_spec_prep)
_spec_prep.loader.exec_module(_prep_mod)
_read_local_corpus = _prep_mod._read_local_corpus
_deduplicate = _prep_mod._deduplicate
_split_train_val = _prep_mod._split_train_val
_repeat_to_chars = _prep_mod._repeat_to_chars
_clean_line = _prep_mod._clean_line
_normalize_unicode = _prep_mod._normalize_unicode

# Import tokenizer
_tokenizer_path = _step12_dir / "tokenizer.py"
_spec_tok = importlib.util.spec_from_file_location("_step12_tok", _tokenizer_path)
_tok_mod = importlib.util.module_from_spec(_spec_tok)
_spec_tok.loader.exec_module(_tok_mod)
BPETokenizer = _tok_mod.BPETokenizer


class TestCorpusPreparation:
    """Tests for corpus preparation functions."""

    def test_clean_line_drops_short(self) -> None:
        """Lines shorter than 4 chars should be dropped."""
        assert _clean_line("hi") is None
        assert _clean_line("hello") == "hello"
        assert _clean_line("") is None

    def test_clean_line_normalizes_whitespace(self) -> None:
        """Extra whitespace should be normalized."""
        result = _clean_line("hello   world")
        assert result == "hello world"

    def test_deduplicate_removes_exact_duplicates(self) -> None:
        """Exact duplicates should be removed."""
        lines = ["hello", "world", "hello", "foo", "world"]
        result = _deduplicate(lines)
        assert result == ["hello", "world", "foo"]

    def test_deduplicate_preserves_order(self) -> None:
        """First occurrence order should be preserved."""
        lines = ["a", "b", "c", "a", "b"]
        result = _deduplicate(lines)
        assert result.index("a") < result.index("b") < result.index("c")

    def test_split_before_repeat(self) -> None:
        """Split should happen before any repetition."""
        lines = [f"line{i}" for i in range(100)]
        train, val = _split_train_val(lines, train_ratio=0.98, seed=42)
        # 98% of 100 = 98
        assert len(train) + len(val) == 100
        assert len(train) == 98
        assert len(val) == 2

    def test_val_lines_not_in_train(self) -> None:
        """Val lines should not appear in train split."""
        lines = [f"unique_line_{i}" for i in range(50)]
        train, val = _split_train_val(lines, train_ratio=0.8, seed=123)
        train_set = set(train)
        for v in val:
            assert v not in train_set

    def test_repeat_to_chars_increases(self) -> None:
        """Repeat should increase line count to reach target."""
        lines = ["hello world", "foo bar"]
        result, rounds = _repeat_to_chars(lines, target_chars=100, source_name="test")
        joined = "\n".join(result)
        assert len(joined) >= 100
        assert rounds >= 1

    def test_read_local_corpus_finds_sources(self) -> None:
        """Local source reading should find available files."""
        lines, stats = _read_local_corpus()
        assert len(lines) > 0
        assert isinstance(stats, dict)


class TestTokenizer:
    """Tests for BPE tokenizer."""

    def test_char_level_train_basic(self) -> None:
        """Char-level tokenizer should build vocab from characters."""
        tok = BPETokenizer(vocab_size=100)
        tok.train_char_level(["hello", "world"])
        assert len(tok) > 0
        assert "<unk>" in tok._vocab
        assert "<pad>" in tok._vocab

    def test_special_token_ids_are_fixed(self) -> None:
        """特殊 token 必须固定为 0..3，供 pad/eos 约定使用。"""
        expected = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
        tok = BPETokenizer(vocab_size=100)
        tok.train_char_level(["hello world"])
        for token, idx in expected.items():
            assert tok._vocab[token] == idx

        tok2 = BPETokenizer(vocab_size=60)
        tok2.train("the quick brown fox " * 20, vocab_size=60)
        for token, idx in expected.items():
            assert tok2._vocab[token] == idx
        assert tok2.encode("the")[0] != tok2._vocab["<unk>"]

    def test_char_level_roundtrip(self) -> None:
        """Char-level encode/decode should round-trip on trained chars."""
        tok = BPETokenizer(vocab_size=100)
        # Train on text containing all chars we'll test with
        tok.train_char_level(["hello world hi"])
        text = "hi"
        encoded = tok.encode(text)
        decoded = tok.decode(encoded)
        assert decoded == text

    def test_bpe_train_and_encode(self) -> None:
        """BPE tokenizer should train and encode text."""
        tok = BPETokenizer(vocab_size=50)
        tok.train("the quick brown fox jumps over the lazy dog")
        assert len(tok) > 0
        assert len(tok._merges) >= 0
        encoded = tok.encode("the quick")
        assert len(encoded) > 0

    def test_bpe_roundtrip_on_sample(self) -> None:
        """BPE should round-trip exactly on the sample corpus."""
        sample_path = _step12_dir / "data_sample" / "sample_corpus.txt"
        if not sample_path.exists():
            pytest.skip("sample_corpus.txt not found")
        with open(sample_path, "r", encoding="utf-8") as f:
            text = f.read()
        # Use smaller vocab for speed
        tok = BPETokenizer(vocab_size=200)
        tok.train(text[:2000])  # First 2000 chars
        # Test round-trip on a few sentences
        sentences = [s for s in text.split("\n") if s.strip()][:5]
        for sent in sentences:
            enc = tok.encode(sent)
            dec = tok.decode(enc)
            assert dec == sent, f"Round-trip failed: '{sent}' -> {enc} -> '{dec}'"

    def test_save_load_preserves_vocab(self) -> None:
        """Save and load should preserve vocabulary."""
        tok = BPETokenizer(vocab_size=100)
        tok.train("hello world hello world")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name
        tok.save(path)
        tok2 = BPETokenizer.load(path)
        assert tok2._vocab == tok._vocab
        assert tok2._merges == tok._merges
        import os
        os.unlink(path)

    def test_save_load_preserves_encoding(self) -> None:
        """Save and load should produce same encodings."""
        tok = BPETokenizer(vocab_size=100)
        tok.train("hello world foo bar")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name
        tok.save(path)
        tok2 = BPETokenizer.load(path)
        assert tok2.encode("hello world") == tok.encode("hello world")
        import os
        os.unlink(path)

    def test_unknown_char_maps_to_unk(self) -> None:
        """Unknown characters should map to <unk> token."""
        tok = BPETokenizer(vocab_size=50)
        tok.train("hello world")
        unk_id = tok._vocab["<unk>"]
        enc = tok.encode("xyz")  # 'xyz' not in training text
        assert unk_id in enc

    def test_determinism_same_seed_corpus(self) -> None:
        """Same seed and corpus should produce identical vocab."""
        text = "the quick brown fox jumps over the lazy dog\n" * 10
        tok1 = BPETokenizer(vocab_size=80)
        tok1.train(text)
        tok2 = BPETokenizer(vocab_size=80)
        tok2.train(text)
        assert tok1._vocab == tok2._vocab
        assert tok1._merges == tok2._merges

    def test_cli_smoke(self) -> None:
        """CLI should run without error on small input."""
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("hello world\nfoo bar\nhello foo\n")
            corpus_path = f.name
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            out_path = f.name

        # Run CLI
        old_argv = sys.argv
        try:
            sys.argv = ["tokenizer.py", "--corpus", corpus_path, "--vocab-size", "50", "--out", out_path]
            _tok_mod.main()
        finally:
            sys.argv = old_argv

        # Verify output
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "vocab" in data
        assert "merges" in data
        assert len(data["vocab"]) > 0

        import os
        os.unlink(corpus_path)
        os.unlink(out_path)

    def test_prepare_corpus_cli_smoke(self) -> None:
        """prepare_corpus CLI should run without error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            old_argv = sys.argv
            try:
                sys.argv = [
                    "prepare_corpus.py",
                    "--source", "local",
                    "--chars", "2000",
                    "--seed", "42",
                    "--out-dir", tmpdir,
                ]
                _prep_mod.main()
            finally:
                sys.argv = old_argv

            # Verify outputs exist
            assert (pathlib.Path(tmpdir) / "train.txt").exists()
            assert (pathlib.Path(tmpdir) / "val.txt").exists()
            assert (pathlib.Path(tmpdir) / "corpus_stats.json").exists()

    def test_compression_ratio(self) -> None:
        """Token count should be less than character count (compression)."""
        sample_path = _step12_dir / "data_sample" / "sample_corpus.txt"
        if not sample_path.exists():
            pytest.skip("sample_corpus.txt not found")
        with open(sample_path, "r", encoding="utf-8") as f:
            text = f.read()
        tok = BPETokenizer(vocab_size=150)
        tok.train(text[:2000])
        enc = tok.encode(text[:500])
        char_count = len(text[:500])
        token_count = len(enc)
        # BPE should compress (fewer tokens than chars for repetitive text)
        ratio = char_count / token_count if token_count > 0 else 0
        assert ratio >= 1.0, f"No compression: {char_count} chars -> {token_count} tokens"
