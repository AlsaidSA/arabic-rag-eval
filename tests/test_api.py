from fastapi.testclient import TestClient

from arabic_rag_eval.api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] == 12


def test_search_arabic():
    response = client.get("/search", params={"q": "التشكيل والتطويل", "k": 3})
    assert response.status_code == 200
    results = response.json()["results"]
    assert results
    assert results[0]["doc_id"] == "rag-arabic-ar"
    assert results[0]["score"] > 0


def test_search_post_english():
    response = client.post("/search", json={"query": "BM25 term frequency", "k": 3})
    assert response.status_code == 200
    assert response.json()["results"][0]["doc_id"] == "bm25-en"


def test_ask_returns_cited_answer():
    response = client.get(
        "/ask", params={"q": "كيف أتعامل مع القيم المفقودة في البيانات؟"}
    )
    assert response.status_code == 200
    body = response.json()
    assert "data-quality-ar" in body["citations"]
    assert "[data-quality-ar]" in body["answer"]
    assert body["sources"]


def test_ask_post():
    response = client.post(
        "/ask", json={"question": "How does cosine similarity compare vectors?"}
    )
    assert response.status_code == 200
    assert "embeddings-en" in response.json()["citations"]


def test_evaluate_endpoint():
    response = client.get("/evaluate", params={"k": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["num_questions"] == 12
    assert "recall_at_k" in body
    assert "mrr" in body
    assert "citation_coverage" in body
