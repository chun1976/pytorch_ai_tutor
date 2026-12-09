#!/usr/bin/env python3
"""Every one of the 36 roadmap capabilities must point at a real landing spot."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
MATRIX = ROOT / "docs" / "plans" / "roadmap-matrix.md"


def rows() -> list[list[str]]:
    out = []
    for line in MATRIX.read_text(encoding="utf-8").splitlines():
        if re.match(r"\| \d{2} \|", line):
            out.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return out


def test_all_36_present_and_unique():
    steps = [int(row[0]) for row in rows()]
    assert steps == list(range(1, 37))


def test_no_capability_is_left_dangling():
    for step, topic, verdict, where, status in rows():
        assert where and where != "—", f"Step {step} ({topic}) has no landing spot"
        assert status and not status.startswith("⬜"), f"Step {step} ({topic}) is undecided"


def test_landing_paths_exist():
    for step, topic, verdict, where, status in rows():
        for match in re.findall(r"`([^`]+)`", where):
            if "/" in match and not match.startswith("step"):
                assert (ROOT / match).exists(), f"Step {step}: missing {match}"
