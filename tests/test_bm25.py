from arabic_rag_eval.answer import answer_question
from arabic_rag_eval.bm25 import BM25Index, Document
from arabic_rag_eval.data import load_corpus


def test_arabic_query_retrieves_arabic_doc_first():
    index = BM25Index(load_corpus())
    results = index.search("لماذا نحذف التشكيل والتطويل قبل البحث؟")
    assert results
    assert results[0].doc_id == "rag-arabic-ar"
    assert results[0].lang == "ar"


def test_arabic_query_without_hamza_still_matches():
    index = BM25Index(
        [
            Document(id="a", title="الألف والهمزة", text="توحيد صور الألف يسهل البحث", lang="ar"),
            Document(id="b", title="الطقس", text="الجو حار في الصيف", lang="ar"),
        ]
    )
    results = index.search("الالف والهمزه")
    assert results[0].doc_id == "a"


def test_english_query_ranks_relevant_doc_first():
    index = BM25Index(load_corpus())
    results = index.search("cosine similarity embedding vectors")
    assert results[0].doc_id == "embeddings-en"


def test_scores_are_positive_and_sorted():
    index = BM25Index(load_corpus())
    results = index.search("الرياض المترو الأحياء", k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


def test_no_match_returns_empty():
    index = BM25Index(load_corpus())
    assert index.search("zxqwv ukjhg") == []


def test_k_limits_results():
    index = BM25Index(load_corpus())
    assert len(index.search("البيانات النموذج البحث", k=2)) <= 2


def test_extractive_answer_cites_sources():
    index = BM25Index(load_corpus())
    answer = answer_question(index, "كيف أتعامل مع القيم المفقودة في البيانات؟")
    assert "data-quality-ar" in answer.citations
    assert "[data-quality-ar]" in answer.answer


def test_answer_with_no_match_has_no_citations():
    index = BM25Index(load_corpus())
    answer = answer_question(index, "zxqwv ukjhg")
    assert answer.citations == []
    assert answer.sources == []
