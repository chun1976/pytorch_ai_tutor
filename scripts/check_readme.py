#!/usr/bin/env python3
"""Guard rails for README claims: counts, chapter paths and links must be real.

    python scripts/check_readme.py

Exits non-zero when the README drifts from the repository.
"""
from __future__ import annotations

import os
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
LINK = re.compile(r"\]\(([^)\s]+?)(#[^)]*)?\)")
CD = re.compile(r"\(cd ([A-Za-z0-9_./-]+)")


def runnable_chapters() -> int:
    count = 0
    for path in sorted(ROOT.glob("step*")):
        if path.is_dir() and any(path.glob("*.py")):
            count += 1
    return count


def figure_count() -> int:
    return len(list((ROOT / "docs" / "figures").glob("*.png")))


def check() -> list[str]:
    text = README.read_text(encoding="utf-8")
    issues: list[str] = []

    claimed = re.search(r"(\d+) 个可运行章节", text)
    if not claimed:
        issues.append("README 未声明可运行章节数")
    elif int(claimed.group(1)) != runnable_chapters():
        issues.append(f"章节数不符：README 写 {claimed.group(1)}，实际 {runnable_chapters()}")

    claimed_fig = re.search(r"(\d+) 张图", text)
    if claimed_fig and int(claimed_fig.group(1)) != figure_count():
        issues.append(f"图数不符：README 写 {claimed_fig.group(1)}，实际 {figure_count()}")

    for target in CD.findall(text):
        if not (ROOT / target).is_dir():
            issues.append(f"命令引用了不存在的目录：{target}")

    for match in LINK.finditer(text):
        link = match.group(1)
        if link.startswith(("http://", "https://", "mailto:", "#", "/")) or "://" in link:
            continue
        target = posixpath.normpath(posixpath.join(".", link))
        if not (ROOT / target).exists():
            issues.append(f"链接失效：{link}")

    return issues


def main() -> int:
    issues = check()
    if issues:
        for issue in issues:
            print(f"[fail] {issue}")
        return 1
    print(f"[ok] README 一致：{runnable_chapters()} 个可运行章节，{figure_count()} 张图")
    return 0


if __name__ == "__main__":
    sys.exit(main())
