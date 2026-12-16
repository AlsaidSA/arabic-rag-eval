"""Tokenization on top of Arabic normalization."""

from __future__ import annotations

import re

from .normalize import normalize_arabic

# Arabic letters (U+0621-U+064A), Latin letters, and digits. Punctuation,
# including Arabic punctuation like ، and ؟, separates tokens.
_TOKEN_RE = re.compile(r"[0-9a-z\u0621-\u064a]+")


def tokenize(text: str, *, teh_marbuta_to_heh: bool = True) -> list[str]:
    """Normalize ``text`` and split it into search tokens.

    >>> tokenize("البحث في الرياض، عام ٢٠٢٦!")
    ['البحث', 'في', 'الرياض', 'عام', '2026']
    >>> tokenize("BM25 ranking, explained")
    ['bm25', 'ranking', 'explained']
    """
    normalized = normalize_arabic(text, teh_marbuta_to_heh=teh_marbuta_to_heh)
    return _TOKEN_RE.findall(normalized)


def contains_arabic(text: str) -> bool:
    """Return True if ``text`` contains at least one Arabic letter."""
    return any("\u0621" <= ch <= "\u064a" for ch in text)
