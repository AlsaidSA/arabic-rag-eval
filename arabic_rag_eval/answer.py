"""Extractive answers with citations.

This module does not call a language model. It retrieves passages with
BM25, picks the sentences that mention the query terms, and joins them
with a ``[doc_id]`` citation after each sentence. Every word in the
answer comes from a retrieved document, so the citation can be checked
against the source.

A generative step is on the roadmap as a pluggable option: pass the
same retrieved passages to a model of your choice and keep the
citations. Until that exists, I would rather return honest extracts
than pretend a model wrote something.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .bm25 import BM25Index, SearchResult
from .tokenize import contains_arabic, tokenize

_SENTENCE_RE = re.compile(r"[^.!؟?。]+[.!؟?。]?")


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[str]
    sources: list[SearchResult]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "sources": [s.to_dict() for s in self.sources],
        }


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def _best_sentence(text: str, query_terms: set[str]) -> str:
    sentences = _sentences(text)
    if not sentences:
        return text.strip()
    return max(
        sentences,
        key=lambda s: len(query_terms & set(tokenize(s))),
    )


def answer_question(index: BM25Index, question: str, k: int = 3) -> Answer:
    """Answer ``question`` extractively from the top ``k`` documents."""
    sources = index.search(question, k=k)
    if not sources:
        if contains_arabic(question):
            text = "لم أجد في المستندات المتاحة ما يجيب عن هذا السؤال."
        else:
            text = "I could not find anything in the available documents that answers this."
        return Answer(question=question, answer=text, citations=[], sources=[])

    query_terms = set(tokenize(question))
    parts: list[str] = []
    citations: list[str] = []
    for source in sources:
        sentence = _best_sentence(source.text, query_terms)
        parts.append(f"{sentence} [{source.doc_id}]")
        citations.append(source.doc_id)
    return Answer(
        question=question,
        answer=" ".join(parts),
        citations=citations,
        sources=sources,
    )
