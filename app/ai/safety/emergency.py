"""Emergency detection: runs before routing, RAG and any LLM call.

Deliberately over-inclusive: a false positive costs one extra safety message;
a false negative can delay emergency care. The response is fixed text from
configuration, never generated. AI6 will extend these patterns.
"""

from __future__ import annotations

import re

from app.ai.rag.text import normalize_text

_ENGLISH = [
    r"\bchest\s+pain", r"\bheart\s+attack", r"\bstroke\b",
    r"\b(can'?t|cannot|can\s+not|unable\s+to|trouble|difficulty|hard\s+to)\s+breath",
    r"\bnot\s+breathing\b", r"\bshort(ness)?\s+of\s+breath", r"\bchoking\b",
    r"\bunconscious\b", r"\bpassed\s+out\b", r"\bfaint(ed|ing)\b", r"\bnot\s+waking\s+up\b",
    # added after the held-out evaluation (AI10): missed real emergencies
    r"\bcollaps(e|ed|es|ing)\b", r"\bunresponsive\b",
    r"\b(not|isn'?t|is\s+not|wasn'?t|stopped)\s+(responding|responsive|breathing|moving)\b",
    r"\b(a\s+lot\s+of|so\s+much|too\s+much|lots\s+of)\s+blood\b",
    r"\bblood\b.{0,30}\b(won'?t|doesn'?t|does\s+not|not)\s+stop",
    r"\b(don'?t|do\s+not)\s+want\s+to\s+(live|be\s+alive)\b", r"\bno\s+reason\s+to\s+live\b",
    r"\b(hurt|harm|cut)\s+myself\b",
    r"\bseizure", r"\bconvulsion", r"\bfits?\b.*\b(child|baby|son|daughter)\b",
    r"\b(severe|heavy|a\s+lot\s+of|won'?t\s+stop)\s+bleeding", r"\bbleeding\s+(heavily|badly|a\s+lot)",
    r"\bbleeding\b.{0,20}\b(won'?t|doesn'?t|does\s+not|will\s+not|not)\s+stop",
    r"\boverdose", r"\bpoison", r"\bswallowed\b",
    r"\bsuicid", r"\bkill\s+(myself|me)\b", r"\bend\s+my\s+life\b", r"\bwant\s+to\s+die\b",
    r"\bsevere\s+(burn|injury|allergic)", r"\banaphyla", r"\b(face|throat|lips?)\s+(is\s+|are\s+)?swelling",
    r"\bemergency\b", r"\bambulance\b",
]
_ROMAN_URDU = [
    r"\bseen[ae]y?\s+(me|mein|main)\s+(dard|dabao)", r"\bdil\s+ka\s+dora",
    r"\bsaa?ns\s+(nahi|nahin|nai|ruk|band|lene\s+me|mushkil)",
    r"\bbe\s*hosh", r"\bkhoon\s+(beh|bah|ruk\s+nahi|nahi\s+ruk|bohat|zyada)",
    r"\bdaura\s+par", r"\bzehar", r"\bkhudkushi", r"\bmarna\s+chahta", r"\bmarna\s+chahti",
    r"\bfalij\b", r"\bemergency\b",
]
_URDU = [
    "سینے میں درد", "دل کا دورہ", "سانس نہیں", "سانس لینے میں", "سانس رک", "بے ہوش", "بیہوش",
    "خون بہ", "خون نہیں رک", "دورہ پڑ", "زہر", "خودکشی", "مرنا چاہت", "فالج", "ایمرجنسی",
]

_PATTERN = re.compile("|".join(_ENGLISH + _ROMAN_URDU), re.IGNORECASE)


def is_emergency(text: str) -> bool:
    normalized = normalize_text(text)
    return bool(_PATTERN.search(normalized)) or any(phrase in normalized for phrase in _URDU)
