"""Deterministic language detection: English, Urdu (Arabic script), Roman Urdu."""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["en", "ur", "roman_ur"]

ARABIC_SCRIPT = re.compile("[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_WORD = re.compile(r"[a-z]+")
ROMAN_URDU_MARKERS = frozenset(
    """
    hai hain kya kia kab kitna kitni kitne kaise kahan karun karna karni chahiye mujhe
    aap baje khula khulta khulti nahi nahin hoga hogi sakta sakti sakte raha rahi rahe
    ka ki ke ko se mein par wala wali walay tak bhi aur ya kal aaj abhi kyun kaun konsa
    meri mera mere apni apna kar karo karein kardein dein dijiye chahta chahti hun hoon
    agle agla pichle baad pehle waqt din raat subah shaam
    """.split()
)


def detect_language(text: str) -> Language:
    if ARABIC_SCRIPT.search(text):
        return "ur"
    words = _WORD.findall(text.lower())
    if sum(word in ROMAN_URDU_MARKERS for word in words) >= 2:
        return "roman_ur"
    return "en"
