import pytest

from arabic_rag_eval.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("short text", max_words=10, overlap_words=2) == ["short text"]


def test_word_chunks_with_overlap():
    text = "one two three four five"
    assert chunk_text(text, max_words=2, overlap_words=1) == [
        "one two",
        "two three",
        "three four",
        "four five",
    ]


def test_word_chunks_without_overlap_cover_everything_once():
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_text(text, max_words=3, overlap_words=0)
    assert chunks == ["w0 w1 w2", "w3 w4 w5", "w6 w7 w8", "w9"]


def test_char_chunks_respect_limit():
    text = "alpha beta gamma delta epsilon zeta"
    chunks = chunk_text(text, max_chars=16, overlap_chars=0)
    assert all(len(chunk) <= 16 for chunk in chunks)
    assert " ".join(chunks) == text


def test_char_chunks_carry_overlap():
    text = "alpha beta gamma delta"
    chunks = chunk_text(text, max_chars=16, overlap_chars=5)
    assert len(chunks) >= 2
    # The last word of the first chunk reappears at the start of the next.
    assert chunks[1].split()[0] == chunks[0].split()[-1]


def test_empty_text():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("a b c", max_words=2, overlap_words=2)
    with pytest.raises(ValueError):
        chunk_text("a b c", max_chars=10, overlap_chars=10)
