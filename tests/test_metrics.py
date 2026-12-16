import pytest

from arabic_rag_eval.evaluate import run_evaluation
from arabic_rag_eval.metrics import (
    citation_coverage,
    mean_recall_at_k,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_known_values():
    assert recall_at_k(["a", "b", "c"], ["b"], k=1) == 0.0
    assert recall_at_k(["a", "b", "c"], ["b"], k=2) == 1.0
    assert recall_at_k(["a", "b", "c"], ["b", "d"], k=3) == 0.5
    assert recall_at_k([], ["a"], k=5) == 0.0


def test_reciprocal_rank_known_values():
    assert reciprocal_rank(["a", "b"], ["a"]) == 1.0
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert reciprocal_rank(["a", "b", "c", "d"], ["d"]) == 0.25
    assert reciprocal_rank(["a", "b"], ["z"]) == 0.0


def test_mean_metrics_known_values():
    rankings = [(["a", "b"], ["a"]), (["a", "b"], ["b"])]
    assert mean_reciprocal_rank(rankings) == pytest.approx(0.75)
    assert mean_recall_at_k(rankings, k=1) == pytest.approx(0.5)
    assert mean_recall_at_k(rankings, k=2) == pytest.approx(1.0)
    assert mean_reciprocal_rank([]) == 0.0


def test_citation_coverage_known_values():
    citations = [["a"], ["x", "y"], []]
    expected = [["a"], ["b"], ["c"]]
    assert citation_coverage(citations, expected) == pytest.approx(1 / 3)
    assert citation_coverage([], []) == 0.0


def test_evaluation_harness_runs_on_sample_data():
    results = run_evaluation(k=5)
    assert results["num_documents"] == 12
    assert results["num_questions"] == 12
    assert 0.0 <= results["recall_at_k"] <= 1.0
    assert 0.0 <= results["mrr"] <= 1.0
    assert 0.0 <= results["citation_coverage"] <= 1.0
    assert len(results["details"]) == 12
