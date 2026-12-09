#!/usr/bin/env python3
"""README must stay true: counts, chapter paths and links are checked."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import check_readme  # noqa: E402


def test_readme_is_consistent():
    issues = check_readme.check()
    assert not issues, "\n".join(issues)


def test_counts_are_non_trivial():
    assert check_readme.runnable_chapters() >= 20
    assert check_readme.figure_count() >= 20
