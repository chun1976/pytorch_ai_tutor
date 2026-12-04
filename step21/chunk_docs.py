#!/usr/bin/env python3
"""Step 21.3: structure-aware chunking with span-level coverage guarantees.

Chunks are *contiguous spans* of the section text, so coverage is provable:
    spans[0].start == section.start
    spans[i+1].start <= spans[i].end          (overlap, never a gap)
    spans[-1].end  == section.end
Code fences are never cut: if a boundary lands inside a fence the chunk is
extended to the fence end (and the over-long chunk is reported).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
FENCE = re.compile(r"^```", re.M)
SENTENCE_ENDS = ("\n\n", "\n", "。", ". ", "！", "？", "；", "; ", "，", ", ")


def split_sections(text: str) -> list[dict]:
    """Return sections with heading path and absolute [start, end) spans.

    Headings inside fenced code blocks are *not* section boundaries — otherwise
    a ``# comment`` in a code sample would split the fence and break coverage.
    """
    fences = fence_spans(text)

    def in_fence(position: int) -> bool:
        return any(begin <= position < end for begin, end in fences)

    lines = text.split("\n")
    sections = []
    stack: list[tuple[int, str]] = []
    offset = 0
    current = {"path": [], "start": 0}
    for line in lines:
        match = HEADING.match(line)
        if match and not in_fence(offset):
            if offset > current["start"]:
                sections.append({"path": " > ".join(current["path"]) or "(root)",
                                 "start": current["start"], "end": offset})
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            current = {"path": [title for _, title in stack], "start": offset}
        offset += len(line) + 1
    if offset > current["start"]:
        sections.append({"path": " > ".join(current["path"]) or "(root)",
                         "start": current["start"], "end": len(text)})
    return sections or [{"path": "(root)", "start": 0, "end": len(text)}]


def fence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], None
    for match in FENCE.finditer(text):
        if start is None:
            start = match.start()
        else:
            spans.append((start, match.end()))
            start = None
    if start is not None:                       # unclosed fence → protect to EOF
        spans.append((start, len(text)))
    return spans


def _inside_fence(position: int, fences: list[tuple[int, int]]) -> tuple[int, int] | None:
    for begin, end in fences:
        if begin < position < end:
            return begin, end
    return None


def _choose_end(text: str, start: int, limit: int, fences: list[tuple[int, int]]) -> int:
    floor = start + max(1, (limit - start) // 2)
    for separator in SENTENCE_ENDS:
        index = text.rfind(separator, floor, limit)
        if index != -1:
            limit = index + len(separator)
            break
    fence = _inside_fence(limit, fences)
    if fence:
        limit = fence[1]                         # never cut a code block
    return max(limit, start + 1)


def chunk_section(text: str, start: int, end: int, max_chars: int, overlap: int,
                  fences: list[tuple[int, int]]) -> list[tuple[int, int]]:
    spans = []
    cursor = start
    while cursor < end:
        limit = min(cursor + max_chars, end)
        chosen = end if limit == end else _choose_end(text, cursor, limit, fences)
        spans.append((cursor, chosen))
        if chosen >= end:
            break
        next_start = max(chosen - overlap, cursor + 1)
        fence = _inside_fence(next_start, fences)
        if fence:
            next_start = min(fence[1], end)      # restart after the protected block
        if next_start >= chosen:                 # pathological: force progress
            next_start = chosen
        cursor = next_start
    return spans


def check_coverage(text: str, spans: list[tuple[int, int]], start: int, end: int) -> bool:
    if not spans:
        return False
    if spans[0][0] != start or spans[-1][1] != end:
        return False
    for (_, previous_end), (next_start, _) in zip(spans, spans[1:]):
        if next_start > previous_end:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="structure-aware chunking")
    parser.add_argument("--input", default=str(HERE / "data" / "docs_tagged.jsonl"))
    parser.add_argument("--out", default=str(HERE / "data" / "chunks.jsonl"))
    parser.add_argument("--max-chars", type=int, default=480)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines()]
    out_rows = []
    oversized = 0
    coverage_failures = 0
    for record in rows:
        text = Path(record["path"]).read_text(encoding="utf-8")
        fences = fence_spans(text)
        for section in split_sections(text):
            spans = chunk_section(text, section["start"], section["end"],
                                  args.max_chars, args.overlap, fences)
            if not args.no_check and not check_coverage(text, spans, section["start"],
                                                        section["end"]):
                coverage_failures += 1
            for index, (start, end) in enumerate(spans):
                chunk_text = text[start:end].strip()
                if not chunk_text:
                    continue
                oversized += int(end - start > args.max_chars * 1.5)
                out_rows.append({
                    "chunk_id": f"{record['doc_id']}::{section['path']}::{index:03d}",
                    "doc_id": record["doc_id"],
                    "title": record["title"],
                    "section": section["path"],
                    "start": start,
                    "end": end,
                    "chars": end - start,
                    "tags": record["tags"],
                    "source": record["source"],
                    "text": chunk_text,
                })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    sizes = sorted(row["chars"] for row in out_rows)
    print(f"[chunk] {len(out_rows)} chunks from {len(rows)} documents")
    print(f"[chunk] coverage failures={coverage_failures} oversized(>1.5×max)={oversized}")
    if sizes:
        print(f"[chunk] chars: min={sizes[0]} median={sizes[len(sizes)//2]} max={sizes[-1]}")
    print(f"[chunk] → {out}")


if __name__ == "__main__":
    main()
