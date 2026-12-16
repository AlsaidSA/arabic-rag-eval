"""Arabic-first retrieval and evaluation, with a BM25 baseline."""

from .answer import Answer, answer_question
from .bm25 import BM25Index, Document, SearchResult
from .chunking import chunk_text
from .normalize import normalize_arabic
from .tokenize import tokenize

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "BM25Index",
    "Document",
    "SearchResult",
    "answer_question",
    "chunk_text",
    "normalize_arabic",
    "tokenize",
    "__version__",
]
