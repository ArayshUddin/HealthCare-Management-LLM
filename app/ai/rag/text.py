"""Text normalisation and keyword tokenisation.

The same normalisation is applied at ingestion and at query time so that
document text and user queries compare equal.
"""

import re
import unicodedata

# PDF text layers often encode Urdu with Arabic presentation forms or with the
# Arabic (not Urdu) code point for a letter. Users type the Urdu code points.
_URDU_LETTER_MAP = str.maketrans({
    "ي": "ی",  # ARABIC YEH -> FARSI YEH (Urdu choti yeh)
    "ى": "ی",  # ALEF MAKSURA -> FARSI YEH
    "ك": "ک",  # ARABIC KAF -> KEHEH (Urdu kaf)
    "ه": "ہ",  # ARABIC HEH -> HEH GOAL (Urdu heh)
    "ڻ": "ٹ",  # RNOON (font mis-mapping) -> TTEH
})

_INVISIBLE = re.compile("[​-‏‪-‮⁠-⁤﻿ـ]")
_WHITESPACE = re.compile(r"[ \t  - 　]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_TOKEN = re.compile(r"\w+", re.UNICODE)

# Small, conservative stop-word lists (English + Roman Urdu). Keyword search is
# a recall booster next to semantic search, so precision here matters little.
STOP_WORDS = frozenset(
    """
    a an and are as at be by can could do does for from had has have how i if in
    is it its me my of on or our please should tell than that the their them
    there these this to us was we what when where which who why will with would
    you your yes no not much many any some get got
    ka ki ke ko kya kia hai hain ho se mein main mujhe aap ap kab kaise kahan kitna
    kitni kitne ya aur bhi tak liye ye yeh woh wo
    """.split()
)


def normalize_text(text: str) -> str:
    """NFKC + Urdu letter unification + whitespace cleanup."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_URDU_LETTER_MAP)
    text = _INVISIBLE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_WHITESPACE.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def term_coverage(terms: list[str], text: str) -> float:
    """Fraction of search terms that prefix-match some word of ``text``."""
    if not terms:
        return 0.0
    words = _TOKEN.findall(normalize_text(text).lower())
    return sum(any(word.startswith(term) for word in words) for term in terms) / len(terms)


def keyword_terms(text: str) -> list[str]:
    """Distinct, lower-cased search terms without stop words.

    Light stemming for Latin-script words, used with prefix matching:
    a trailing plural "s" is dropped ("fees" -> "fee"), and long words are cut
    to a stem ("cardiologist" -> "cardiolog", which also matches "cardiology").
    """
    terms: list[str] = []
    seen: set[str] = set()
    for token in _TOKEN.findall(normalize_text(text).lower()):
        if token in STOP_WORDS or (token.isascii() and len(token) < 2):
            continue
        if token.isascii() and token.isalpha():
            if len(token) > 3 and token.endswith("s"):
                token = token[:-1]
            if len(token) >= 8:
                token = token[: max(6, len(token) - 3)]
        if token not in seen:
            seen.add(token)
            terms.append(token)
    return terms
