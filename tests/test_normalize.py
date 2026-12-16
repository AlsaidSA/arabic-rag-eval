from arabic_rag_eval.normalize import normalize_arabic
from arabic_rag_eval.tokenize import tokenize


def test_removes_diacritics():
    assert normalize_arabic("السَّلَامُ عَلَيْكُم") == "السلام عليكم"


def test_removes_tatweel():
    assert normalize_arabic("الســـلام") == "السلام"


def test_alef_variants_become_plain_alef():
    assert normalize_arabic("أحمد إبراهيم آدم") == "احمد ابراهيم ادم"


def test_alef_maksura_becomes_yeh():
    assert normalize_arabic("على موسى") == "علي موسي"


def test_teh_marbuta_default_and_opt_out():
    assert normalize_arabic("مدرسة") == "مدرسه"
    assert normalize_arabic("مدرسة", teh_marbuta_to_heh=False) == "مدرسة"


def test_arabic_indic_digits_become_ascii():
    assert normalize_arabic("سنة ٢٠٢٦") == "سنه 2026"
    assert normalize_arabic("عدد ۴۵") == "عدد 45"


def test_english_is_lowercased():
    assert normalize_arabic("BM25 Ranking") == "bm25 ranking"


def test_tokenize_arabic_with_punctuation_and_digits():
    assert tokenize("البحث في الرياض، عام ٢٠٢٦!") == [
        "البحث",
        "في",
        "الرياض",
        "عام",
        "2026",
    ]


def test_tokenize_english():
    assert tokenize("BM25 ranking, explained.") == ["bm25", "ranking", "explained"]


def test_empty_input():
    assert normalize_arabic("") == ""
    assert tokenize("   ؟! ") == []
