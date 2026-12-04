#!/usr/bin/env python3
"""Step 21.1: convert MD / HTML / DOCX / PPTX / PDF into clean Markdown.

Output layout:
    data/docs_md/{doc_id}.md
    data/docs_manifest.jsonl   (one line per input document)

PDF text comes from pypdf (layout is not reconstructed — that limitation is
stated in the README); DOCX tables become pipe tables; PPTX slides become
headings + bullets; HTML goes through markdownify.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORTED = {".md", ".markdown", ".html", ".htm", ".docx", ".pptx", ".pdf"}

_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_BLANK = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip() + "\n"


def _table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = "| " + " | ".join(cell.strip() or " " for cell in rows[0]) + " |"
    separator = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = ["| " + " | ".join(cell.strip() or " " for cell in row) + " |"
            for row in rows[1:]]
    return "\n".join([header, separator, *body])


def html_to_md(path: Path) -> str:
    from markdownify import markdownify
    return markdownify(path.read_text(encoding="utf-8", errors="ignore"),
                       heading_style="ATX", bullets="-")


def docx_to_md(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    blocks: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower()
        if style.startswith("heading"):
            level = "".join(ch for ch in style if ch.isdigit()) or "1"
            blocks.append("#" * min(6, int(level)) + " " + text)
        else:
            blocks.append(text)
    for table in document.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        blocks.append(_table_to_markdown(rows))
    return "\n\n".join(blocks)


def pptx_to_md(path: Path) -> str:
    from pptx import Presentation

    presentation = Presentation(str(path))
    blocks: list[str] = []
    for index, slide in enumerate(presentation.slides, start=1):
        title = ""
        bullets: list[str] = []
        for shape in slide.shapes:
            if not getattr(shape, "has_text_frame", False):
                continue
            for paragraph in shape.text_frame.paragraphs:
                text = "".join(run.text for run in paragraph.runs).strip()
                if not text:
                    continue
                if not title and (shape == slide.shapes.title if slide.shapes.title else False):
                    title = text
                elif not title and paragraph.level == 0 and not bullets:
                    title = text
                else:
                    bullets.append("  " * paragraph.level + "- " + text)
        blocks.append(f"## Slide {index}: {title or '(untitled)'}")
        blocks.extend(bullets)
    return "\n\n".join(blocks)


def pdf_to_md(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append(f"## Page {index}\n\n{text}")
    return "\n\n".join(pages)


def convert(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".html", ".htm"}:
        return html_to_md(path)
    if suffix == ".docx":
        return docx_to_md(path)
    if suffix == ".pptx":
        return pptx_to_md(path)
    if suffix == ".pdf":
        return pdf_to_md(path)
    raise ValueError(f"unsupported format: {suffix}")


def doc_id_for(path: Path, root: Path) -> str:
    try:
        relative = path.relative_to(root)
    except ValueError:
        relative = Path(path.name)
    # root prefix + original suffix: keeps per-directory README.md distinct
    stem = f"{root.name}__{relative}".replace("\\", "/").replace("/", "__")
    return re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]", "_", stem)


def first_heading(markdown: str, fallback: str) -> str:
    for line in markdown.split("\n"):
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return fallback


_SKIP_PARTS = {"node_modules", ".git", "__pycache__", ".env"}


def collect_inputs(inputs: list[Path], exclude: Path | None = None) -> list[tuple[Path, Path]]:
    """Return (file, root) pairs; ``root`` is used to derive stable doc ids."""
    exclude_resolved = exclude.resolve() if exclude else None
    pairs: list[tuple[Path, Path]] = []
    for item in inputs:
        if item.is_file():
            if item.suffix.lower() in SUPPORTED:
                pairs.append((item, item.parent))
            continue
        for path in sorted(item.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED:
                continue
            if any(part in _SKIP_PARTS for part in path.parts):
                continue
            if exclude_resolved is not None and exclude_resolved in [
                    parent.resolve() for parent in path.parents]:
                continue
            pairs.append((path, item))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="convert documents to Markdown")
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--out", default=str(HERE / "data" / "docs_md"))
    parser.add_argument("--manifest", default=str(HERE / "data" / "docs_manifest.jsonl"))
    args = parser.parse_args()

    inputs = [Path(p) for p in args.input]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    files = collect_inputs(inputs, exclude=out_dir)
    print(f"[prepare] {len(files)} input files")
    records = []
    for path, root in files:
        record = {"source": str(path), "format": path.suffix.lower().lstrip(".")}
        try:
            markdown = normalize(convert(path))
            doc_id = doc_id_for(path, root)
            (out_dir / f"{doc_id}.md").write_text(markdown, encoding="utf-8")
            record.update({"doc_id": doc_id, "title": first_heading(markdown, path.stem),
                           "chars": len(markdown), "status": "ok"})
        except Exception as exc:  # noqa: BLE001 - report and continue
            record.update({"doc_id": None, "status": "error", "error": str(exc)[:200]})
        records.append(record)

    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    ok = sum(1 for r in records if r["status"] == "ok")
    print(f"[prepare] ok={ok} failed={len(records) - ok} → {out_dir}")
    formats = sorted({r["format"] for r in records if r["status"] == "ok"})
    print(f"[prepare] formats: {formats}")


if __name__ == "__main__":
    main()
