"""Arabic text normalization for search.

The goal is matching, not rewriting text for display. Two spellings that a
reader would treat as the same word should produce the same token, so a
query typed without diacritics still finds a document that has them.

Rules applied by :func:`normalize_arabic`:

- Remove diacritics (tashkeel): U+064B--U+065F and U+0670.
- Remove tatweel / kashida (U+0640), the stretch character in words
  like ``الســلام``.
- Map alef variants (أ إ آ ٱ) to plain alef (ا).
- Map alef maksura (ى) to yeh (ي), so ``على`` and ``علي`` match.
- Optionally map teh marbuta (ة) to heh (ه). This is on by default
  because people often type ه at the end of a word when searching
  (``مدرسه`` for ``مدرسة``). It can merge a few distinct words, so it
  is a parameter: pass ``teh_marbuta_to_heh=False`` to keep ة as is.
- Map Arabic-Indic digits (٠١٢٣٤٥٦٧٨٩) and Eastern Arabic-Indic
  digits (۰۱۲۳۴۵۶۷۸۹) to ASCII digits (0-9).
- Lowercase Latin letters, so English text matches case-insensitively.
"""

from __future__ import annotations

import re

# Diacritics (fathatan..sukun and friends) plus superscript alef.
_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670]")
_TATWEEL = "\u0640"

_ALEF_VARIANTS = str.maketrans(
    {
        "أ": "ا",  # alef with hamza above
        "إ": "ا",  # alef with hamza below
        "آ": "ا",  # alef with madda
        "ٱ": "ا",  # alef wasla
        "ى": "ي",  # alef maksura -> yeh
    }
)

_DIGITS = str.maketrans(
    {
        **{chr(0x0660 + i): str(i) for i in range(10)},  # ٠-٩
        **{chr(0x06F0 + i): str(i) for i in range(10)},  # ۰-۹
    }
)


def normalize_arabic(text: str, *, teh_marbuta_to_heh: bool = True) -> str:
    """Return ``text`` normalized for search matching.

    >>> normalize_arabic("السَّلَامُ عَلَيْكُم")
    'السلام عليكم'
    >>> normalize_arabic("مدرسة")
    'مدرسه'
    >>> normalize_arabic("مدرسة", teh_marbuta_to_heh=False)
    'مدرسة'
    >>> normalize_arabic("سنة ٢٠٢٦")
    'سنه 2026'
    """
    if not text:
        return ""
    result = _DIACRITICS.sub("", text)
    result = result.replace(_TATWEEL, "")
    result = result.translate(_ALEF_VARIANTS)
    result = result.translate(_DIGITS)
    if teh_marbuta_to_heh:
        result = result.replace("ة", "ه")
    return result.lower()
