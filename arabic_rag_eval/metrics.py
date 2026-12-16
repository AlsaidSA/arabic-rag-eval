"""Retrieval metrics: Recall@k, MRR, and citation coverage."""

from __future__ import annotations


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Fraction of expected documents found in the top ``k`` results."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not expected_ids:
        return 0.0
    found = len(set(retrieved_ids[:k]) & set(expected_ids))
    return found / len(set(expected_ids))


def reciprocal_rank(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """1 / rank of the first expected document, or 0 if none appears."""
    expected = set(expected_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(rankings: list[tuple[list[str], list[str]]]) -> float:
    """Mean reciprocal rank over (retrieved, expected) pairs."""
    if not rankings:
        return 0.0
    return sum(reciprocal_rank(r, e) for r, e in rankings) / len(rankings)


def mean_recall_at_k(
    rankings: list[tuple[list[str], list[str]]], k: int
) -> float:
    if not rankings:
        return 0.0
    return sum(recall_at_k(r, e, k) for r, e in rankings) / len(rankings)


def citation_coverage(
    citations_per_question: list[list[str]],
    expected_per_question: list[list[str]],
) -> float:
    """Fraction of questions whose answer cites an expected document.

    This checks that the answer a reader sees actually points at a
    document that was labelled relevant, not just that retrieval found
    it somewhere in the list.
    """
    if not expected_per_question:
        return 0.0
    covered = sum(
        1
        for citations, expected in zip(citations_per_question, expected_per_question)
        if set(citations) & set(expected)
    )
    return covered / len(expected_per_question)
