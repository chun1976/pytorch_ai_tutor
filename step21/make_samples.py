#!/usr/bin/env python3
"""Step 21: generate deterministic sample documents in four formats.

Fixtures are rebuilt (not committed as binaries) so the converter tests have a
known ground truth: each file contains the same three facts, a table and a code
block, which the converters must preserve.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "samples"

TITLE = "Sample document: retrieval facts"
FACTS = [
    "RRF fuses ranked lists by summing 1/(k + rank).",
    "BM25 saturates term frequency with k1 and normalises by document length with b.",
    "MMR trades relevance against redundancy with lambda.",
]
CODE = "score = sum(1.0 / (k + rank) for rank in ranks)"
TABLE = [["component", "role"], ["bm25", "sparse retrieval"], ["dense", "semantic retrieval"]]


def write_markdown() -> None:
    lines = [f"# {TITLE}", ""]
    lines += [f"- {fact}" for fact in FACTS]
    lines += ["", "| component | role |", "| --- | --- |"]
    lines += [f"| {row[0]} | {row[1]} |" for row in TABLE[1:]]
    lines += ["", "```python", CODE, "```", ""]
    (OUT / "sample.md").write_text("\n".join(lines), encoding="utf-8")


def write_html() -> None:
    rows = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in TABLE[1:])
    html = f"""<!doctype html><html><body>
<h1>{TITLE}</h1>
<ul>{''.join(f'<li>{fact}</li>' for fact in FACTS)}</ul>
<table><tr><th>component</th><th>role</th></tr>{rows}</table>
<pre><code>{CODE}</code></pre>
</body></html>"""
    (OUT / "sample.html").write_text(html, encoding="utf-8")


def write_docx() -> None:
    import docx

    document = docx.Document()
    document.add_heading(TITLE, level=1)
    for fact in FACTS:
        document.add_paragraph(fact, style="List Bullet")
    table = document.add_table(rows=len(TABLE), cols=2)
    for row_index, row in enumerate(TABLE):
        for col_index, value in enumerate(row):
            table.cell(row_index, col_index).text = value
    document.add_paragraph(CODE)
    document.save(str(OUT / "sample.docx"))


def write_pptx() -> None:
    from pptx import Presentation
    from pptx.util import Inches

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = TITLE
    body = slide.placeholders[1].text_frame
    body.text = FACTS[0]
    for fact in FACTS[1:]:
        paragraph = body.add_paragraph()
        paragraph.text = fact
    second = presentation.slides.add_slide(presentation.slide_layouts[5])
    second.shapes.title.text = "Fusion code"
    box = second.shapes.add_textbox(Inches(1), Inches(2), Inches(8), Inches(2))
    box.text_frame.text = CODE
    presentation.save(str(OUT / "sample.pptx"))


def write_pdf() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)
    pdf.multi_cell(pdf.epw, 8, TITLE)
    pdf.set_font("Helvetica", size=11)
    for fact in FACTS:
        pdf.multi_cell(pdf.epw, 6, "- " + fact)
    pdf.multi_cell(pdf.epw, 6, "Component / role: bm25 = sparse retrieval; dense = semantic retrieval.")
    pdf.multi_cell(pdf.epw, 6, "Code: " + CODE)
    pdf.output(str(OUT / "sample.pdf"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_markdown()
    write_html()
    write_docx()
    write_pptx()
    write_pdf()
    print(f"[samples] written to {OUT}")
    for path in sorted(OUT.iterdir()):
        print(f"  {path.name:12s} {path.stat().st_size:>6} bytes")


if __name__ == "__main__":
    main()
