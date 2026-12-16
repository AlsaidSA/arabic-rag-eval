"""FastAPI app exposing search, extractive answers, and evaluation.

Run it with:
    uvicorn arabic_rag_eval.api:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from .answer import answer_question
from .bm25 import BM25Index
from .data import load_corpus
from .evaluate import run_evaluation

app = FastAPI(
    title="Arabic RAG Eval",
    description=(
        "BM25 search over a small Arabic/English sample corpus, with "
        "extractive cited answers and a labelled evaluation harness."
    ),
    version="0.1.0",
)

# The sample corpus is small, so the index is built once at startup and
# kept in memory.
index = BM25Index(load_corpus())


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["التشكيل والتطويل"])
    k: int = Field(5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["لماذا نحذف التشكيل قبل البحث؟"])
    k: int = Field(3, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(index)}


@app.get("/search")
def search_get(
    q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=20)
) -> dict:
    results = index.search(q, k=k)
    return {"query": q, "results": [r.to_dict() for r in results]}


@app.post("/search")
def search_post(request: SearchRequest) -> dict:
    results = index.search(request.query, k=request.k)
    return {"query": request.query, "results": [r.to_dict() for r in results]}


@app.get("/ask")
def ask_get(
    q: str = Query(..., min_length=1), k: int = Query(3, ge=1, le=20)
) -> dict:
    return answer_question(index, q, k=k).to_dict()


@app.post("/ask")
def ask_post(request: AskRequest) -> dict:
    return answer_question(index, request.question, k=request.k).to_dict()


@app.get("/evaluate")
def evaluate(k: int = Query(5, ge=1, le=20)) -> dict:
    return run_evaluation(k=k)
