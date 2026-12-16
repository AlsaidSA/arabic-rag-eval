"""A small BM25 index over Arabic and English documents.

BM25 is a keyword ranking method: a document scores higher when it
contains the query terms often, when those terms are rare across the
corpus, and it is penalized for being long. It needs no training and
no embeddings, which makes it a good baseline to measure a fancier
retriever against.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .tokenize import tokenize


@dataclass
class Document:
    id: str
    title: str
    text: str
    lang: str = "en"


@dataclass
class SearchResult:
    doc_id: str
    title: str
    text: str
    lang: str
    score: float

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "lang": self.lang,
            "score": round(self.score, 4),
        }


@dataclass
class BM25Index:
    """In-memory BM25 index. Build it once, then call :meth:`search`."""

    documents: list[Document] = field(default_factory=list)
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self._doc_tokens: list[list[str]] = []
        self._doc_freq: Counter[str] = Counter()
        for doc in self.documents:
            # Title terms count twice: a match in the title is a strong
            # signal for these short documents.
            tokens = tokenize(doc.title) * 2 + tokenize(doc.text)
            self._doc_tokens.append(tokens)
            self._doc_freq.update(set(tokens))
        total = sum(len(tokens) for tokens in self._doc_tokens)
        self._avg_len = total / len(self._doc_tokens) if self._doc_tokens else 0.0

    def __len__(self) -> int:
        return len(self.documents)

    def _idf(self, term: str) -> float:
        n = len(self.documents)
        df = self._doc_freq.get(term, 0)
        # The +1 inside the log keeps the value positive even for terms
        # that appear in more than half the documents.
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Return the top ``k`` documents for ``query``, best first.

        Documents with a zero score (no query term present) are left out.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        query_terms = tokenize(query)
        if not query_terms or not self.documents:
            return []

        results: list[SearchResult] = []
        for doc, tokens in zip(self.documents, self._doc_tokens):
            if not tokens:
                continue
            counts = Counter(tokens)
            doc_len = len(tokens)
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (
                    1 - self.b + self.b * doc_len / self._avg_len
                )
                score += self._idf(term) * (tf * (self.k1 + 1)) / denom
            if score > 0:
                results.append(
                    SearchResult(
                        doc_id=doc.id,
                        title=doc.title,
                        text=doc.text,
                        lang=doc.lang,
                        score=score,
                    )
                )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]
