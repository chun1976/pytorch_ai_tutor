#!/usr/bin/env python3
"""Math knowledge base must stay checkable: structure, figures, sources."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
if str(_ROOT / "mathviz") not in sys.path:
    sys.path.insert(0, str(_ROOT / "mathviz"))

import check as math_check  # noqa: E402

MATH_DIR = _ROOT / "docs" / "math"
FIGURES = _ROOT / "docs" / "figures"


def test_all_topics_pass_check():
    results = math_check.check_all(MATH_DIR)
    assert results, "no math topics found"
    broken = {name: errors for name, errors in results.items() if errors}
    assert not broken, broken


def test_every_declared_figure_exists_and_is_non_empty():
    for path in sorted(MATH_DIR.glob("*.md")):
        if path.name == "README.md":
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("- 图:"):
                figure = line.split("`")[1]
                target = (path.parent / figure).resolve()
                assert target.exists(), f"{path.name}: missing {figure}"
                assert target.stat().st_size > 10_000, f"{path.name}: figure too small"


def test_new_figures_are_registered_in_the_generator():
    import plots
    assert {"dpo", "gae", "moe", "decay"} <= set(plots.FIGURES)


def test_no_orphan_figures():
    """Every generated figure must be referenced by at least one math topic."""
    referenced = set()
    for md in MATH_DIR.glob("*.md"):
        if md.name == "README.md":
            continue
        text = md.read_text(encoding="utf-8")
        for name in __import__("re").findall(r"([0-9]{2}-[A-Za-z0-9\-]+\.png)", text):
            referenced.add(name)
    on_disk = {p.name for p in FIGURES.glob("*.png")}
    orphans = on_disk - referenced
    assert not orphans, f"figures never referenced: {sorted(orphans)}"
