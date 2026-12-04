#!/usr/bin/env python3
"""Step 21.7: retrieval → numbered evidence → answer with citations / refusal.

The default answerer is extractive (best sentence from the top chunk) because the
course LM (Step 11/12, char-level, EM≈0 in Step 16) cannot answer questions.
The LLM answerer is an interface (`--answerer llm`) intentionally not wired to a
model; the README documents why.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from bm25 import tokenize
from retriever import Retriever

HERE = Path(__file__).resolve().parent
CITATION = re.compile(r"\[(\d+)\]")


def build_prompt(query: str, evidence: list[dict], max_chars: int = 4000) -> str:
    lines = [
        "请只根据下面的证据回答问题；证据不足时回答\"根据现有资料无法回答\"。",
        "引用格式：[编号]。",
        "",
        "证据：",
    ]
    used = 0
    for index, item in enumerate(evidence, start=1):
        text = " ".join(item["text"].split())
        budget = max_chars - used
        if budget <= 0:
            break
        snippet = text[:budget]
        used += len(snippet)
        lines.append(f"[{index}] {snippet}")
    lines += ["", f"问题：{query}", "答案："]
    return "\n".join(lines)


def best_sentence(text: str, query: str) -> str:
    query_tokens = set(tokenize(query))
    # Chinese punctuation is not followed by a space, so split right after it.
    sentences = [s.strip() for s in re.split(r"(?<=[。！？])|(?<=[.!?])\s+|\n+", text)
                 if s.strip()]
    if not sentences:
        return text.strip()
    scored = [(len(query_tokens & set(tokenize(sentence))) / (len(query_tokens) or 1), -i, sentence)
              for i, sentence in enumerate(sentences)]
    return max(scored)[2]


def abstain_score(query: str, evidence: list[dict], retriever: Retriever) -> float:
    """Lexical-support score: unseen query terms + missing coverage in top-1.

    A pure score threshold does not separate answerable from unanswerable
    questions on this corpus (a weather question can score 0.54 cosine), so the
    signal is "how much of the query is actually present in the evidence".
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return 1.0
    vocabulary = {token for tokens in retriever.tokens for token in tokens}
    unseen = sum(1 for token in query_tokens if token not in vocabulary) / len(query_tokens)
    top_tokens = set(tokenize(evidence[0]["text"])) if evidence else set()
    coverage = sum(1 for token in query_tokens if token in top_tokens) / len(query_tokens)
    return round(0.5 * unseen + 0.5 * (1.0 - coverage), 4)


def answer(query: str, retriever: Retriever, mode: str = "hybrid", top_k: int = 5,
           threshold: float = 0.44, rerank: bool = False) -> dict:
    evidence = retriever.search(query, mode=mode, top_k=top_k, rerank=rerank)
    support = abstain_score(query, evidence, retriever)
    if not evidence or support > threshold:
        return {"answer": "根据现有资料无法回答。", "citations": [], "refused": True,
                "abstain_score": support, "evidence": evidence, "prompt": ""}
    sentence = best_sentence(evidence[0]["text"], query)
    cited = f"{sentence} [1]"
    citations = [int(match) for match in CITATION.findall(cited)]
    valid = bool(citations) and all(1 <= number <= len(evidence) for number in citations)
    return {
        "answer": cited,
        "citations": citations,
        "citations_valid": valid,
        "refused": False,
        "abstain_score": support,
        "evidence": evidence,
        "prompt": build_prompt(query, evidence),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG answer pipeline")
    parser.add_argument("--index", default=str(HERE / "data" / "index"))
    parser.add_argument("--query", required=True)
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.46,
                        help="abstain when lexical-support score exceeds this")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()

    retriever = Retriever(Path(args.index))
    result = answer(args.query, retriever, args.mode, args.top_k, args.threshold, args.rerank)
    if args.show_prompt and result["prompt"]:
        print(result["prompt"], "\n" + "-" * 60)
    print(result["answer"])
    print("refused:", result["refused"], "| support:", result.get("abstain_score"),
          "| citations:", result["citations"])
    for index, item in enumerate(result["evidence"], start=1):
        print(f"  [{index}] {item['score']:.4f} {item['doc_id']} :: {item['section']}")


if __name__ == "__main__":
    main()
