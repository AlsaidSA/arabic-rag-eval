"""Split long documents into overlapping chunks for retrieval.

Chunk size can be given in words (the default) or in characters.
Overlap keeps a sentence that falls on a boundary findable from
either side of the cut.
"""

from __future__ import annotations


def chunk_text(
    text: str,
    *,
    max_words: int = 120,
    overlap_words: int = 20,
    max_chars: int | None = None,
    overlap_chars: int = 0,
) -> list[str]:
    """Split ``text`` into chunks.

    By default chunks hold at most ``max_words`` words and consecutive
    chunks share ``overlap_words`` words. Pass ``max_chars`` to size
    chunks by characters instead (splitting on word boundaries where
    possible); ``overlap_chars`` then controls the overlap.

    >>> chunk_text("one two three four five", max_words=2, overlap_words=1)
    ['one two', 'two three', 'three four', 'four five']
    >>> chunk_text("short text", max_words=10, overlap_words=2)
    ['short text']
    >>> chunk_text("")
    []
    """
    words = text.split()
    if not words:
        return []

    if max_chars is not None:
        return _chunk_by_chars(words, max_chars, overlap_chars)

    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words")

    if len(words) <= max_words:
        return [" ".join(words)]

    step = max_words - overlap_words
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
        start += step
    return chunks


def _chunk_by_chars(words: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added = len(word) if not current else len(word) + 1
        if current and current_len + added > max_chars:
            chunks.append(" ".join(current))
            # Carry trailing words worth roughly overlap_chars into the
            # next chunk.
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                extra = len(prev) if not carry else len(prev) + 1
                if carry_len + extra > overlap_chars:
                    break
                carry.insert(0, prev)
                carry_len += extra
            current = carry
            current_len = carry_len
            added = len(word) if not current else len(word) + 1
        current.append(word)
        current_len += added

    if current:
        chunks.append(" ".join(current))
    return chunks
