#!/usr/bin/env python3
"""Validate the math knowledge base: structure, code anchors, figures, sources.

    python mathviz/check.py
    python mathviz/check.py --dir docs/math
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_HEADINGS = ("原理", "推导", "几何", "应用", "参考")
URL = re.compile(r"https?://[^\s)>\]]+")
BACKTICK = re.compile(r"`([^`]+)`")


def check_file(path: Path) -> list[str]:
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")

    if not text.startswith("# "):
        errors.append("missing top-level title")
    for heading in REQUIRED_HEADINGS:
        if f"## {heading}" not in text:
            errors.append(f"missing heading: {heading}")

    anchors = []
    figure = None
    extra: list[str] = []
    for line in text.splitlines():
        if line.startswith("- 代码锚点:"):
            anchors = BACKTICK.findall(line)
        elif line.startswith("- 图:"):
            found = BACKTICK.findall(line)
            figure = found[0] if found else None
        elif line.startswith("- 附加图:"):
            extra = BACKTICK.findall(line)

    if not anchors:
        errors.append("no code anchor")
    for anchor in anchors:
        if not (ROOT / anchor).exists():
            errors.append(f"code anchor does not exist: {anchor}")

    for item in extra:
        if not (path.parent / item).exists():
            errors.append(f"extra figure does not exist: {item}")

    if not figure:
        errors.append("no figure declared")
    else:
        if not (path.parent / figure).exists():
            errors.append(f"figure does not exist: {figure}")
        if figure.split("/")[-1] not in text.split("- 图:")[-1]:
            errors.append("figure not declared on the 图 line")

    urls = URL.findall(text)
    if len(urls) < 2:
        errors.append(f"needs >=2 external sources, found {len(urls)}")

    return errors


def check_all(directory: Path) -> dict[str, list[str]]:
    results: dict[str, list[str]] = {}
    for path in sorted(directory.glob("*.md")):
        if path.name == "README.md":
            continue
        results[path.name] = check_file(path)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(ROOT / "docs" / "math"))
    args = parser.parse_args()

    directory = Path(args.dir)
    if not directory.exists():
        print(f"[fail] no such directory: {directory}")
        return 2

    results = check_all(directory)
    if not results:
        print("[fail] no topic files found")
        return 2

    failed = 0
    for name, errors in results.items():
        if errors:
            failed += 1
            print(f"[fail] {name}")
            for error in errors:
                print(f"       - {error}")
        else:
            print(f"[ok]   {name}")

    print(f"\n{len(results) - failed}/{len(results)} topics pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
