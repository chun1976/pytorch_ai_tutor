#!/usr/bin/env python3
"""Step 21.2: attach document metadata (front-matter equivalent) and tags.

Output: one JSON line per document with a validated schema:
    doc_id, title, source, format, tags, created_at, path, chars

Tags come from a transparent keyword map (no LLM): the chapter's point is the
schema and the coverage report, not tag quality.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

TAG_RULES = {
    "dpo": ("dpo", "preference", "reward model"),
    "moe": ("moe", "expert", "router", "capacity"),
    "rag": ("rag", "retriev", "bm25", "rrf", "chunk", "citation"),
    "inference": ("kv cache", "batching", "speculative", "serving", "fastapi"),
    "evaluation": ("ppl", "metric", "judge", "contamination", "eval"),
    "quantization": ("quant", "int8", "nf4", "gptq"),
    "sft": ("sft", "lora", "instruction"),
    "ppo": ("ppo", "grpo", "rlhf", "gae"),
    "scaling": ("scaling law", "power law", "chinchilla"),
    "long-context": ("rope", "yarn", "ntk", "needle"),
    "multimodal": ("clip", "caption", "image", "vision"),
}

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def parse_front_matter(text: str) -> tuple[dict, str]:
    match = FRONT_MATTER.match(text)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).split("\n"):
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = value.strip("'\"")
    return meta, text[match.end():]


def infer_tags(title: str, body: str) -> list[str]:
    haystack = (title + "\n" + body).lower()
    tags = []
    for tag, needles in TAG_RULES.items():
        hits = sum(haystack.count(needle) for needle in needles)
        if hits >= 2:
            tags.append(tag)
    return tags


def validate(record: dict) -> list[str]:
    errors = []
    required = {"doc_id": str, "title": str, "source": str, "format": str,
                "tags": list, "created_at": str, "path": str, "chars": int}
    for key, expected in required.items():
        if key not in record:
            errors.append(f"missing {key}")
        elif not isinstance(record[key], expected):
            errors.append(f"{key} must be {expected.__name__}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="tag converted documents")
    parser.add_argument("--input", default=str(HERE / "data" / "docs_md"))
    parser.add_argument("--manifest", default=str(HERE / "data" / "docs_manifest.jsonl"))
    parser.add_argument("--out", default=str(HERE / "data" / "docs_tagged.jsonl"))
    args = parser.parse_args()

    manifest = {}
    manifest_path = Path(args.manifest)
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("doc_id"):
                manifest[record["doc_id"]] = record

    rows, errors = [], 0
    for path in sorted(Path(args.input).glob("*.md")):
        doc_id = path.stem
        text = path.read_text(encoding="utf-8")
        front, body = parse_front_matter(text)
        source = manifest.get(doc_id, {})
        title = front.get("title") or source.get("title") or path.stem
        created_at = front.get("created_at") or time.strftime(
            "%Y-%m-%d", time.localtime(path.stat().st_mtime))
        record = {
            "doc_id": doc_id,
            "title": title,
            "source": source.get("source", ""),
            "format": source.get("format", path.suffix.lstrip(".")),
            "tags": front.get("tags") or infer_tags(title, body),
            "created_at": created_at,
            "path": str(path),
            "chars": len(body),
        }
        problem = validate(record)
        if problem:
            errors += 1
            print(f"[tag] schema error {doc_id}: {problem}")
            continue
        rows.append(record)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in rows:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    distribution = {}
    for record in rows:
        for tag in record["tags"]:
            distribution[tag] = distribution.get(tag, 0) + 1
    print(f"[tag] {len(rows)} documents, schema errors={errors}")
    print("[tag] tag distribution:",
          dict(sorted(distribution.items(), key=lambda item: -item[1])[:8]))
    print(f"[tag] → {out}")


if __name__ == "__main__":
    main()
