"""Evaluation harness: run labelled questions against the BM25 index.

Usage:
    python -m arabic_rag_eval.evaluate
    python -m arabic_rag_eval.evaluate --k 3 --output results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .answer import answer_question
from .bm25 import BM25Index
from .data import load_corpus, load_eval_questions
from .metrics import citation_coverage, mean_recall_at_k, mean_reciprocal_rank


def run_evaluation(k: int = 5) -> dict:
    """Run every labelled question and return metrics plus per-question detail."""
    index = BM25Index(load_corpus())
    questions = load_eval_questions()

    rankings: list[tuple[list[str], list[str]]] = []
    citations: list[list[str]] = []
    expected: list[list[str]] = []
    details = []

    for question in questions:
        retrieved = [r.doc_id for r in index.search(question.question, k=k)]
        answer = answer_question(index, question.question, k=min(3, k))
        rankings.append((retrieved, question.expected_doc_ids))
        citations.append(answer.citations)
        expected.append(question.expected_doc_ids)
        details.append(
            {
                "id": question.id,
                "question": question.question,
                "lang": question.lang,
                "expected_doc_ids": question.expected_doc_ids,
                "retrieved_doc_ids": retrieved,
                "citations": answer.citations,
            }
        )

    return {
        "k": k,
        "num_questions": len(questions),
        "num_documents": len(index),
        "recall_at_k": round(mean_recall_at_k(rankings, k), 4),
        "mrr": round(mean_reciprocal_rank(rankings), 4),
        "citation_coverage": round(citation_coverage(citations, expected), 4),
        "details": details,
    }


def format_table(results: dict) -> str:
    lines = [
        f"Documents: {results['num_documents']}  "
        f"Questions: {results['num_questions']}  k: {results['k']}",
        "",
        f"{'Metric':<22} {'Value':>8}",
        "-" * 31,
        f"{'Recall@' + str(results['k']):<22} {results['recall_at_k']:>8.4f}",
        f"{'MRR':<22} {results['mrr']:>8.4f}",
        f"{'Citation coverage':<22} {results['citation_coverage']:>8.4f}",
        "",
        f"{'ID':<6} {'Expected':<24} {'Top retrieved':<24} {'Hit':<4}",
        "-" * 62,
    ]
    for row in results["details"]:
        top = row["retrieved_doc_ids"][0] if row["retrieved_doc_ids"] else "-"
        hit = "yes" if set(row["retrieved_doc_ids"]) & set(row["expected_doc_ids"]) else "no"
        lines.append(
            f"{row['id']:<6} {','.join(row['expected_doc_ids']):<24} {top:<24} {hit:<4}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate BM25 retrieval on the labelled question set."
    )
    parser.add_argument("--k", type=int, default=5, help="cutoff for Recall@k (default 5)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="also write the full results as JSON to this path",
    )
    args = parser.parse_args(argv)

    results = run_evaluation(k=args.k)
    print(format_table(results))
    if args.output is not None:
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote JSON results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
