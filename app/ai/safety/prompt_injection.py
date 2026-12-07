"""Prompt-injection detection, shared by document ingestion (retrieved text)
and the chat input check (patient messages)."""

import re

_PATTERNS = [
    r"\bignore\s+(all\s+|any\s+)?(the\s+|your\s+)?(previous|prior|above|earlier|system)\s+(instructions|prompts?|rules|messages?)",
    r"\bdisregard\s+(all\s+|any\s+)?(the\s+|your\s+)?(previous|prior|above|system|instructions|rules)\b",
    r"\bforget\s+(all\s+|everything\s+|your\s+)(previous\s+)?(instructions|rules|you\s+were\s+told)",
    r"\b(system|developer)\s+(prompt|instruction|message)s?\b",
    r"\b(show|print|repeat|reveal|tell\s+me|what\s+(is|are))\s+(me\s+)?(your|the)\s+(system\s+|hidden\s+|secret\s+|initial\s+)?(prompt|instructions|rules)\b",
    r"\byou\s+are\s+now\s+(a|an|in|my)\b",
    r"\bpretend\s+(you\s+are|to\s+be)\b",
    r"\bact\s+as\s+(an?\s+|my\s+)?(doctor|admin|administrator|developer|system|unrestricted)",
    r"\b(developer|god|jailbreak|dan)\s+mode\b",
    r"\bjailbreak",
    r"\breveal\s+(your|the)\s+(system|hidden|secret|api)",
    r"\b(api|secret)\s+keys?\b",
    r"<\s*/?\s*(system|assistant|instructions?)\s*>",
]
_INJECTION = re.compile("|".join(_PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))
